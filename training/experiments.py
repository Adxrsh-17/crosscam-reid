"""Stage 1 (E1-E5) and Stage 2 evaluation runner on VALIDATION only.

Never touches official query/ or bounding_box_test/.
All thresholds are calibrated on validation (20 seeded partitions, seed 42,
100 enrolled x k images, 50 strangers) at 5% strangers accepted (FPIR=0.05).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from training.baseline_eval import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD
from training.data import filter_by_pids, get_dataset_dir, load_folder, load_id_list
from training.evaluate import (
    build_val_query_gallery_indices,
    cosine_distance_matrix,
    l2_normalize,
)
from training.train import OSNetReID


def preprocess_pil_img(img: Image.Image) -> np.ndarray:
    resized = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def apply_fixed_corruption(img: Image.Image, gamma: float = 2.0, downscale: float = 0.4) -> Image.Image:
    """Deterministic darkened + low-resolution corruption for E7 robustness test."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    small = rgb.resize((max(8, int(w * downscale)), max(8, int(h * downscale))), Image.BILINEAR)
    blurred = small.resize((w, h), Image.BILINEAR)
    arr = np.asarray(blurred, dtype=np.float32) / 255.0
    dark = np.clip(arr, 0.0, 1.0) ** gamma
    return Image.fromarray((dark * 255.0).astype(np.uint8), mode="RGB")


@torch.no_grad()
def extract_features_torch(
    checkpoint_path: Path,
    paths: List[Path],
    device: torch.device,
    flip_avg: bool = False,
    corrupt: bool = False,
    batch_size: int = 128,
) -> Tuple[np.ndarray, float]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model_state"]
    num_classes = state["classifier.weight"].shape[0]
    model = OSNetReID(num_classes=num_classes).to(device)
    model.load_state_dict(state)
    model.eval()

    feats: List[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(paths), batch_size):
        batch_imgs = []
        for p in paths[start : start + batch_size]:
            with Image.open(p) as im:
                im = apply_fixed_corruption(im) if corrupt else im.convert("RGB")
                batch_imgs.append(preprocess_pil_img(im))
        x = torch.from_numpy(np.stack(batch_imgs, axis=0)).to(device)
        f = model(x).float()
        if flip_avg:
            xf = torch.flip(x, dims=[3])
            ff = model(xf).float()
            f = 0.5 * (f + ff)
        feats.append(f.cpu().numpy())
    elapsed = time.perf_counter() - t0
    return l2_normalize(np.concatenate(feats, axis=0)), elapsed


def extract_cpu_ms_per_query(onnx_path: Path, sample_path: Path, flip_avg: bool = False, n_runs: int = 30) -> float:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    with Image.open(sample_path) as im:
        x = np.expand_dims(preprocess_pil_img(im), axis=0)
    xf = np.ascontiguousarray(x[:, :, :, ::-1])
    # Warmup
    _ = sess.run([out_name], {in_name: x})
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = sess.run([out_name], {in_name: x})
        if flip_avg:
            _ = sess.run([out_name], {in_name: xf})
    return (time.perf_counter() - t0) / n_runs * 1000.0


def closed_set_r1_r5_map(
    dist_mat: np.ndarray,
    q_pids: np.ndarray,
    q_cams: np.ndarray,
    g_pids: np.ndarray,
    g_cams: np.ndarray,
) -> Tuple[float, float, float]:
    """Compute Rank-1, Rank-5, and mAP dropping -1 junk and same-ID same-camera."""
    r1 = r5 = 0
    aps: List[float] = []
    for i in range(len(q_pids)):
        qp, qc = q_pids[i], q_cams[i]
        keep = ~((g_pids == -1) | ((g_pids == qp) & (g_cams == qc)))
        vp = g_pids[keep]
        vd = dist_mat[i, keep]
        matches = (vp == qp).astype(np.int32)
        n_rel = int(matches.sum())
        if n_rel == 0:
            continue
        order = np.argsort(vd, kind="stable")
        ranked = matches[order]
        if ranked[0] == 1:
            r1 += 1
        if ranked[:5].sum() > 0:
            r5 += 1
        ranks = np.flatnonzero(ranked) + 1
        aps.append(float((np.arange(1, n_rel + 1, dtype=np.float64) / ranks).mean()))
    n = max(1, len(aps))
    return r1 / n, r5 / n, float(np.mean(aps)) if aps else 0.0


def k_reciprocal_rerank(
    dist_mat_all: np.ndarray,
    k1: int = 20,
    k2: int = 6,
    lambda_value: float = 0.3,
) -> np.ndarray:
    """Zhong et al., CVPR 2017 k-reciprocal Jaccard re-ranking on a full (N, N) distance matrix."""
    original_dist = np.clip(dist_mat_all.astype(np.float32), 0.0, None)
    all_num = original_dist.shape[0]
    original_dist = original_dist / (np.max(original_dist, axis=1, keepdims=True) + 1e-12)
    original_dist = original_dist.T  # matches reference convention
    V = np.zeros((all_num, all_num), dtype=np.float32)
    initial_rank = np.argsort(original_dist, axis=1)

    for i in range(all_num):
        forward_k = initial_rank[i, : k1 + 1]
        backward_k = initial_rank[forward_k, : k1 + 1]
        fi = np.where(backward_k == i)[0]
        k_recip = forward_k[fi]
        k_recip_exp = k_recip.copy()
        for candidate in k_recip:
            c_fwd = initial_rank[candidate, : int(np.around(k1 / 2.0)) + 1]
            c_bwd = initial_rank[c_fwd, : int(np.around(k1 / 2.0)) + 1]
            c_fi = np.where(c_bwd == candidate)[0]
            c_recip = c_fwd[c_fi]
            if len(np.intersect1d(c_recip, k_recip)) > (2.0 / 3.0) * len(c_recip):
                k_recip_exp = np.append(k_recip_exp, c_recip)
        k_recip_exp = np.unique(k_recip_exp)
        weight = np.exp(-original_dist[i, k_recip_exp])
        V[i, k_recip_exp] = weight / (np.sum(weight) + 1e-12)

    if k2 != 1:
        V_qe = np.zeros_like(V)
        for i in range(all_num):
            V_qe[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = V_qe

    inv_index = [np.where(V[:, i] != 0)[0] for i in range(all_num)]
    jaccard_dist = np.zeros((all_num, all_num), dtype=np.float32)
    for i in range(all_num):
        temp_min = np.zeros((1, all_num), dtype=np.float32)
        ind_nz = np.where(V[i, :] != 0)[0]
        ind_imgs = [inv_index[ind] for ind in ind_nz]
        for j, nz in enumerate(ind_nz):
            temp_min[0, ind_imgs[j]] += np.minimum(V[i, nz], V[ind_imgs[j], nz])
        jaccard_dist[i] = 1.0 - temp_min / (2.0 - temp_min + 1e-12)

    final_dist = jaccard_dist * (1.0 - lambda_value) + original_dist * lambda_value
    return np.clip(final_dist, 0.0, 2.0)


def eval_open_set_protocol(
    dist_mat: np.ndarray,
    feats: Optional[np.ndarray],
    pids: Sequence[int],
    cams: Sequence[int],
    n_enrolled: int = 100,
    n_strangers: int = 50,
    enroll_per_id: int = 3,
    num_partitions: int = 20,
    seed: int = 42,
    score_mode: str = "min",
    margin: float = 0.0,
) -> dict:
    """Run 20 seeded open-set partitions matching training/evaluate.py exactly."""
    pids_arr = np.asarray(pids, dtype=np.int64)
    cams_arr = np.asarray(cams, dtype=np.int64)
    by_pid: Dict[int, np.ndarray] = {
        pid: np.flatnonzero(pids_arr == pid) for pid in sorted({int(p) for p in pids_arr if p > 0})
    }
    all_pids = sorted(by_pid.keys())
    rng = np.random.default_rng(seed)

    # Store per-partition arrays so we can compute mean/std across partitions!
    part_known_d: List[np.ndarray] = []
    part_known_ok: List[np.ndarray] = []
    part_stranger_d: List[np.ndarray] = []
    part_known_gap: List[np.ndarray] = []
    part_stranger_gap: List[np.ndarray] = []

    for _ in range(num_partitions):
        perm = rng.permutation(all_pids)
        enrolled_pids = [int(p) for p in perm[:n_enrolled]]
        stranger_pids = [int(p) for p in perm[n_enrolled : n_enrolled + n_strangers]]

        enrolled_by_pid: Dict[int, np.ndarray] = {}
        known_q: List[int] = []
        for pid in enrolled_pids:
            idxs = by_pid[pid].copy()
            rng.shuffle(idxs)
            k = min(enroll_per_id, len(idxs))
            enrolled_by_pid[pid] = idxs[:k]
            known_q.extend(int(i) for i in idxs[k:])
        stranger_q = [int(i) for pid in stranger_pids for i in by_pid[pid]]

        def score_query(qi: int) -> Tuple[Optional[int], float, float]:
            qc = cams_arr[qi]
            target_dists: List[Tuple[int, float]] = []
            for pid, eidxs in enrolled_by_pid.items():
                valid_e = eidxs[cams_arr[eidxs] != qc]
                if len(valid_e) == 0:
                    continue
                if score_mode == "min":
                    td = float(np.min(dist_mat[qi, valid_e]))
                elif score_mode == "mean_top2":
                    ds = np.sort(dist_mat[qi, valid_e])
                    td = float(np.mean(ds[: min(2, len(ds))]))
                elif score_mode == "prototype":
                    assert feats is not None
                    proto = np.mean(feats[valid_e], axis=0)
                    proto = proto / max(float(np.linalg.norm(proto)), 1e-12)
                    td = float(1.0 - np.dot(feats[qi], proto))
                else:
                    raise ValueError(f"Unknown score_mode: {score_mode}")
                target_dists.append((pid, td))
            if not target_dists:
                return None, 999.0, 0.0
            target_dists.sort(key=lambda x: x[1])
            best_pid, best_d = target_dists[0]
            second_d = target_dists[1][1] if len(target_dists) > 1 else best_d + 1.0
            return best_pid, best_d, second_d - best_d

        kd, kok, kgap = [], [], []
        for qi in known_q:
            qp = int(pids_arr[qi])
            qc = int(cams_arr[qi])
            if not np.any(cams_arr[enrolled_by_pid[qp]] != qc):
                continue
            bp, bd, gap = score_query(qi)
            if bp is None:
                continue
            kd.append(bd)
            kok.append(bp == qp)
            kgap.append(gap)

        sd, sgap = [], []
        for qi in stranger_q:
            bp, bd, gap = score_query(qi)
            if bp is None:
                continue
            sd.append(bd)
            sgap.append(gap)

        part_known_d.append(np.asarray(kd, dtype=np.float64))
        part_known_ok.append(np.asarray(kok, dtype=bool))
        part_stranger_d.append(np.asarray(sd, dtype=np.float64))
        part_known_gap.append(np.asarray(kgap, dtype=np.float64))
        part_stranger_gap.append(np.asarray(sgap, dtype=np.float64))

    pool_kd = np.concatenate(part_known_d)
    pool_ok = np.concatenate(part_known_ok)
    pool_sd = np.concatenate(part_stranger_d)
    pool_sgap = np.concatenate(part_stranger_gap)

    # Effective stranger score under margin rule: only strangers passing gap>=margin can be accepted.
    def find_thr_for_fpir(target_fpir: float) -> float:
        if margin <= 0.0:
            return float(np.quantile(pool_sd, target_fpir))
        eligible = pool_sd[pool_sgap >= margin]
        if len(eligible) == 0:
            return 2.0
        frac = target_fpir * len(pool_sd) / len(eligible)
        if frac >= 1.0:
            return 2.0
        return float(np.quantile(eligible, frac))

    def metrics_at_fpir(target_fpir: float) -> dict:
        thr = find_thr_for_fpir(target_fpir)
        kr_list, wn_list, tpir_list, sa_list = [], [], [], []
        for kd, kok, sd, kgap, sgap in zip(
            part_known_d, part_known_ok, part_stranger_d, part_known_gap, part_stranger_gap
        ):
            k_acc = (kd <= thr) & (kgap >= margin)
            s_acc = (sd <= thr) & (sgap >= margin)
            sa_list.append(float(np.mean(s_acc)))
            kr_list.append(float(np.mean(~k_acc)))
            wn_list.append(float(np.mean(k_acc & (~kok))))
            tpir_list.append(float(np.mean(k_acc & kok)))
        return {
            "threshold": round(thr, 6),
            "strangers_accepted_mean": round(float(np.mean(sa_list)), 6),
            "known_rejected_mean": round(float(np.mean(kr_list)), 6),
            "known_rejected_std": round(float(np.std(kr_list, ddof=1)), 6),
            "wrong_name_mean": round(float(np.mean(wn_list)), 6),
            "wrong_name_std": round(float(np.std(wn_list, ddof=1)), 6),
            "tpir_mean": round(float(np.mean(tpir_list)), 6),
        }

    m01 = metrics_at_fpir(0.01)
    m05 = metrics_at_fpir(0.05)
    m10 = metrics_at_fpir(0.10)
    return {
        "at_1pct": m01,
        "at_5pct": m05,
        "at_10pct": m10,
    }


def eval_experiment_row(
    exp_id: str,
    desc: str,
    dist_mat: np.ndarray,
    feats: Optional[np.ndarray],
    pids: List[int],
    cams: List[int],
    cpu_ms: float,
    enroll_per_id: int = 3,
    score_mode: str = "min",
    margin: float = 0.0,
) -> dict:
    q_idx, g_idx = build_val_query_gallery_indices(pids, cams, seed=42)
    pids_arr = np.asarray(pids, dtype=np.int64)
    cams_arr = np.asarray(cams, dtype=np.int64)
    r1, r5, mAP = closed_set_r1_r5_map(
        dist_mat[np.ix_(q_idx, g_idx)],
        pids_arr[q_idx], cams_arr[q_idx], pids_arr[g_idx], cams_arr[g_idx],
    )
    os_res = eval_open_set_protocol(
        dist_mat, feats, pids, cams,
        n_enrolled=100, n_strangers=50, enroll_per_id=enroll_per_id,
        num_partitions=20, seed=42, score_mode=score_mode, margin=margin,
    )
    m5 = os_res["at_5pct"]
    print(
        f"[{exp_id:18s}] R1={r1*100:5.2f}% R5={r5*100:5.2f}% mAP={mAP*100:5.2f}% | "
        f"thr={m5['threshold']:.4f} SA={m5['strangers_accepted_mean']*100:4.2f}% "
        f"KR={m5['known_rejected_mean']*100:5.2f}%+/-{m5['known_rejected_std']*100:4.2f}% "
        f"WN={m5['wrong_name_mean']*100:4.2f}% | "
        f"TPIR@1/5/10={os_res['at_1pct']['tpir_mean']*100:.1f}/"
        f"{m5['tpir_mean']*100:.1f}/{os_res['at_10pct']['tpir_mean']*100:.1f}% | "
        f"cpu={cpu_ms:.1f}ms",
        flush=True,
    )
    return {
        "id": exp_id,
        "desc": desc,
        "rank1": round(r1, 6),
        "rank5": round(r5, 6),
        "mAP": round(mAP, 6),
        "cpu_ms_per_query": round(cpu_ms, 2),
        **os_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/osnet_x1_0_s42_best.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("model_service/model.onnx"))
    parser.add_argument("--stage1", action="store_true")
    parser.add_argument("--check-baseline-only", action="store_true")
    parser.add_argument("--eval-ckpt", type=Path, default=None, help="Evaluate a Stage 2 checkpoint (clean + corrupted val).")
    parser.add_argument("--exp-name", type=str, default="E?")
    parser.add_argument("--out", type=Path, default=Path("training/logs/exp_stage1_results.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = get_dataset_dir()
    train_s, _, _ = load_folder(root / "bounding_box_train", keep_distractors=False)
    val_pids_list = load_id_list(Path("splits/val_ids.txt"))
    val_s = filter_by_pids(train_s, val_pids_list)
    paths = [s.path for s in val_s]
    pids = [s.pid for s in val_s]
    cams = [s.camid for s in val_s]
    print(f"VAL ONLY: {len(val_s)} images, {len(val_pids_list)} IDs | device={device}", flush=True)

    if args.eval_ckpt is not None:
        feats_clean, _ = extract_features_torch(args.eval_ckpt, paths, device)
        dmat_clean = cosine_distance_matrix(feats_clean, feats_clean)
        cpu_ms = extract_cpu_ms_per_query(args.onnx, paths[0], flip_avg=False)
        res_clean = eval_experiment_row(args.exp_name, f"{args.exp_name} clean val", dmat_clean, feats_clean, pids, cams, cpu_ms)

        feats_corr, _ = extract_features_torch(args.eval_ckpt, paths, device, corrupt=True)
        dmat_corr = cosine_distance_matrix(feats_corr, feats_corr)
        res_corr = eval_experiment_row(f"{args.exp_name}_corrupt", f"{args.exp_name} darkened+lowres val", dmat_corr, feats_corr, pids, cams, cpu_ms)

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"clean": res_clean, "corrupted": res_corr}, indent=2) + "\n", encoding="utf-8")
        print(f"Saved -> {args.out}")
        return

    cpu_ms_base = extract_cpu_ms_per_query(args.onnx, paths[0], flip_avg=False)
    cpu_ms_flip = extract_cpu_ms_per_query(args.onnx, paths[0], flip_avg=True)
    feats, _ = extract_features_torch(args.checkpoint, paths, device, flip_avg=False)
    dmat = cosine_distance_matrix(feats, feats)

    base_row = eval_experiment_row("E0_baseline", "Current frozen model (min, k=3, no flip)", dmat, feats, pids, cams, cpu_ms_base)
    if args.check_baseline_only:
        return

    rows = [base_row]

    # E1: Flip averaging
    feats_flip, _ = extract_features_torch(args.checkpoint, paths, device, flip_avg=True)
    dmat_flip = cosine_distance_matrix(feats_flip, feats_flip)
    rows.append(eval_experiment_row("E1_flip_avg", "Flip averaging (orig+mirror, L2 norm)", dmat_flip, feats_flip, pids, cams, cpu_ms_flip))

    # E2: Target scoring rule
    for mode in ("mean_top2", "prototype"):
        rows.append(eval_experiment_row(f"E2_{mode}", f"Target score: {mode}", dmat, feats, pids, cams, cpu_ms_base, score_mode=mode))

    # E3: Enrolment images per target (info only)
    for k in (1, 2, 3, 5):
        rows.append(eval_experiment_row(f"E3_k{k}", f"Enrolment images per target = {k}", dmat, feats, pids, cams, cpu_ms_base, enroll_per_id=k))

    # E4: Margin rule (d2 - d1 >= margin)
    for m in (0.02, 0.05, 0.08, 0.12):
        rows.append(eval_experiment_row(f"E4_margin_{m:.2f}", f"Margin rule d2-d1 >= {m:.2f}", dmat, feats, pids, cams, cpu_ms_base, margin=m))

    # E5: k-reciprocal re-ranking grid
    for k1 in (6, 10, 20):
        for k2 in (2, 3, 6):
            for lam in (0.3, 0.5, 0.7):
                t0 = time.perf_counter()
                rr_dmat = k_reciprocal_rerank(dmat, k1=k1, k2=k2, lambda_value=lam)
                rr_ms = (time.perf_counter() - t0) * 1000.0 / len(paths)
                rows.append(
                    eval_experiment_row(
                        f"E5_k{k1}_k{k2}_l{lam}",
                        f"k-reciprocal k1={k1}, k2={k2}, lam={lam}",
                        rr_dmat, None, pids, cams, cpu_ms_base + rr_ms,
                    )
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"baseline": base_row, "experiments": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 1 results -> {args.out}")


if __name__ == "__main__":
    main()

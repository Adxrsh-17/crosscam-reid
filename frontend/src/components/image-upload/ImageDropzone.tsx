import { useEffect, useState } from "react";
import { useDropzone } from "react-dropzone";
import { UploadCloud, X } from "lucide-react";
import { cn } from "../../utils/cn";

export function ImageDropzone({
  files,
  onChange,
  multiple = false,
  maxFiles = 1,
  label = "Drag & drop an image here, or click to browse",
}: {
  files: File[];
  onChange: (files: File[]) => void;
  multiple?: boolean;
  maxFiles?: number;
  label?: string;
}) {
  const [previews, setPreviews] = useState<string[]>([]);
  const [broken, setBroken] = useState<Record<number, boolean>>({});

  useEffect(() => {
    const urls = files.map((f) => URL.createObjectURL(f));
    setPreviews(urls);
    setBroken({});
    return () => {
      urls.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [files]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    multiple,
    maxFiles,
    accept: { "image/*": [] },
    onDrop: (accepted) => {
      if (multiple) {
        onChange([...files, ...accepted].slice(0, maxFiles));
      } else if (accepted[0]) {
        onChange([accepted[0]]);
      }
    },
  });

  return (
    <div className="space-y-3">
      <div
        {...getRootProps()}
        className={cn(
          "flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-4 py-6 text-center transition",
          isDragActive
            ? "border-amber-400 bg-amber-950/25"
            : "border-zinc-700 bg-zinc-950/60 hover:border-zinc-500 hover:bg-zinc-900/60",
        )}
      >
        <input {...getInputProps()} />
        <UploadCloud className={cn("h-7 w-7", isDragActive ? "text-amber-400" : "text-zinc-500")} />
        <p className="mt-2 text-xs font-medium text-zinc-200">{label}</p>
        <p className="mt-0.5 text-[11px] text-zinc-500">
          {multiple ? `Up to ${maxFiles} images` : "1 image"} · Max 8 MB each · Tight full-body crop recommended
        </p>
      </div>

      {files.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {files.map((file, idx) => (
            <div
              key={`${file.name}-${idx}`}
              className="group relative flex items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-950 p-1.5 pr-7"
            >
              {!broken[idx] && previews[idx] ? (
                <img
                  src={previews[idx]}
                  alt={file.name}
                  onError={() => setBroken((b) => ({ ...b, [idx]: true }))}
                  className="h-12 w-10 rounded object-contain bg-zinc-900"
                />
              ) : (
                <div className="flex h-12 w-10 items-center justify-center rounded bg-zinc-900 text-[9px] text-zinc-500">
                  FILE
                </div>
              )}
              <div className="max-w-[140px] text-[11px]">
                <p className="truncate font-medium text-zinc-200">{file.name}</p>
                <p className="text-zinc-500">{(file.size / 1024).toFixed(1)} KB</p>
              </div>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onChange(files.filter((_, i) => i !== idx));
                }}
                aria-label={`Remove ${file.name}`}
                className="absolute right-1.5 top-1.5 rounded p-0.5 text-zinc-500 hover:bg-rose-600/20 hover:text-rose-300"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

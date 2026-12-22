# Five Wrong Matches (Official Test, Partition Seed 101)

Threshold: `0.4340`. Images are stored locally in `_private/failures/` only (never committed).

1. **accepted_stranger** — Query ID `1074` (cam `1`) matched ID `1247` (cam `2`) at distance `0.2517` (threshold `0.4340`). Saved to `_private/failures/failure_1_accepted_stranger.png`.
2. **accepted_stranger** — Query ID `0878` (cam `5`) matched ID `0531` (cam `4`) at distance `0.2521` (threshold `0.4340`). Saved to `_private/failures/failure_2_accepted_stranger.png`.
3. **rejected_known** — Query ID `0538` (cam `5`) matched ID `0867` (cam `2`) at distance `0.6088` (threshold `0.4340`). Best true gallery image: ID `0538` (cam `1`) at distance `1.1259`. Saved to `_private/failures/failure_3_rejected_known.png`.
4. **rejected_known** — Query ID `1174` (cam `5`) matched ID `1067` (cam `2`) at distance `0.5333` (threshold `0.4340`). Best true gallery image: ID `1174` (cam `4`) at distance `1.0416`. Saved to `_private/failures/failure_4_rejected_known.png`.
5. **wrong_name** — Query ID `1013` (cam `3`) matched ID `1199` (cam `4`) at distance `0.2541` (threshold `0.4340`). Best true gallery image: ID `1013` (cam `2`) at distance `0.4321`. Saved to `_private/failures/failure_5_wrong_name.png`.

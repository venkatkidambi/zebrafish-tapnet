ORIGINAL ACTUATOR / FORCE RECORDINGS

These are the user's original exports, relocated without editing their bytes
or filenames. Keep raw data here; future synchronized/processed results belong
under output/force/. manifest.json records SHA-256, units/timing context,
frequency mapping, record counts, and the corresponding videos/tracks.
All manifest paths are relative to the repository root.

File                       Frequency   Samples   Recorded time_s
experiment-2-0.5hz.csv      0.5 Hz      1,001     0.000 to 10.000
experiment-3-1hz.csv        1 Hz          509     0.000 to  5.080
experiment-4-2hz.csv        2 Hz          252     0.000 to  2.510

All three specify five cycles, 25 micrometer configured amplitude, and a
10 ms logging interval. Logging rate is not the independent sensor update
rate; retain the age, generation, and new-sample fields when analyzing.
Extra samples beyond the nominal five-cycle duration are preserved.

CSV FORMAT
Row 1: two fields, metadata and a quoted JSON object.
Row 2: the 23 column names.
Rows 3 onward: the recorded samples.
Read with a CSV parser; the first metadata field contains quoted commas.

Main channels: time_s (seconds relative to this actuator run), position_um
and target_um (micrometers), pressure_raw (raw sensor counts), force_n
(newtons), force_mn (millinewtons). The JSON retains configuration, force
calibration, tare, acquisition diagnostics, and timing information.
Exported force_n matches calibration slope * (pressure_raw - force_tare_raw),
within rounding; these values are already tare-referenced. The calibration
model's own method string describes its untared fit. Do not apply the tare
again or reinterpret these samples as untared absolute force.

RECORDED LIMITATIONS FOR LATER ANALYSIS
Every sample in all three exports has force_extrapolated=true. The calibration
is being evaluated outside its stated support; preserving that flag matters
when interpreting quantitative force. The original calibration and raw counts
are retained, not replaced or recalibrated.

Each CSV starts its own time_s at zero. Matching frequency labels do not
establish synchronization with the CZI or the trimmed videos. started_ms is an
actuator-side timestamp, not a known camera offset. The export reports EPOS
timestamps as host_receipt_ms and controller_time_association as unvalidated;
epos_controller_time_s is blank. No camera alignment has been inferred here.

RELOCATION CHECKS
Verified metadata frequencies/counts, row widths, strictly increasing 10 ms
sample times, force-unit/tare consistency, and unchanged file hashes after
moving. No tracking, segmentation, force fitting, or synchronization was rerun.

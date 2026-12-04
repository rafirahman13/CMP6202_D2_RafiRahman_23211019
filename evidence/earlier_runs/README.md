# Earlier runs (kept unchanged)

The results in the report come from the final run of 4 December 2026 (`outputs/`). Two earlier runs had already
read the test file. Their records are kept here exactly as they were written, so that Appendix C of the report
can be checked.

| Folder | What it is | Test-file accesses |
|---|---|---|
| `smoke_run_2026-11-24/` | `python run_all.py --fast`, cheaper settings, own frozen configuration (SHA-256 prefix 771480f0) | 4 (1 scoring, 3 read-only) |
| `first_full_run_2026-11-24/` | first full run, frozen at 2026-11-24T01:32:41+00:00 (SHA-256 prefix a452096f) | 42 (1 scoring, 41 read-only; the last on 27 November) |

The files are `test_access.log`, `final_config.json`, `final_config.sha256` and, for the first full run, `report_numbers.json`
(the numbers of that run, for comparison with the final run). Nothing in this folder is used by the code.

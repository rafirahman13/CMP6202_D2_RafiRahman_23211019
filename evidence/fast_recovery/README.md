# Fast-run recovery (4 December 2026)

`finish-fast.py` is the script I ran on 4 December 2026 after `python run_all.py --fast` stopped with a KeyError in a
supplementary reporting step. It rebuilds that step from the saved results of the fast run and checks that the raw
test-access log and the frozen configuration are unchanged. It does not retrain any model or score the test file again.
Its second half waits for my notebook re-run and then packages the project folder.

The script is kept exactly as I ran it (report Appendix C). Nothing in this folder is used by the code.

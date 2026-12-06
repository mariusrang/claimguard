# CI evidence: run #36 (commit 3165b0d, 5 Dec 2026)

GitHub Actions, workflow `.github/workflows/ci.yml`, on a clean `ubuntu-26.04` runner. Both jobs
passed (test 1 min 7 s, docker-full 18 min 36 s). The raw logs of the steps that matter are in
`run36/`; the lines below are copied from them.

| What | Log line (UTC) | File |
| --- | --- | --- |
| Lint | `16:26:02 All checks passed!` | `run36/1_test.log` |
| Tests | `16:26:17 90 passed in 14.15s` | `run36/1_test.log` |
| SciFact downloaded | `corpus {'n_documents': 5183, ...}`, test 300 claims | `run36/3_Build_the_full_image.log` |
| Weights from the Hugging Face hub, sha256 checked | `16:27:50 verifier downloaded to models/verifier (sha256 4a85b1f04d15, checked)` | `run36/3_Build_the_full_image.log` |
| Dense index built, build-time check | `16:43:23 SUPPORTED` | `run36/3_Build_the_full_image.log` |
| Image built | `16:44:01 naming to docker.io/library/claimguard-full:latest done` | `run36/3_Build_the_full_image.log` |
| Container healthy | `16:44:46 health: healthy` | `run36/4_Run_it_and_wait_until_healthy.log` |
| Non-root user | `test "$(docker exec cg whoami)" = "app"` passed (the step would fail otherwise) | `run36/5_Non-root_user__page_served__known_claim.log` |
| Fine-tuned verifier answers, no public fallback | `16:44:58 SUPPORTED 0.94 claimguard=0.1.0;verifier=models/verifier@4a85b1f04d15;agg=noisy_or;T=2.419;threshold=0.50;top_k=3` | same |

The same run can be opened at https://github.com/mariusrang/claimguard/actions (run #36).

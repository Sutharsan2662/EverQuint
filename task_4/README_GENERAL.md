# AptitudeIQ — General question and visual explanation update

Apply on top of the existing AptitudeIQ web upgrade, from task_4. Extract this ZIP into task_4 and replace matching files. It does not include credentials, the original dataset, or the virtual environment.

Changes: blank input on load, open-ended aptitude instructions for Groq, optional validated visual data (bars, sequence, flow), safe browser rendering, and a worked-step fallback for unsupported diagrams. Original deterministic verification and diagrams are preserved. Generic visualizations are model-generated, not independent proof. Unmatched question patterns remain explicitly unverified, even when arithmetic checks pass. The score is evidence coverage, not calibrated confidence.

Run `python -m unittest tests.test_web tests.test_general_solver` and `python -m tests.smoke_test` from task_4. Then run `python run_web.py`. No new dependencies are needed if the previous web upgrade is installed. Press Ctrl+F5 if browser assets are cached.

Tests here used mocked Groq transport and fixtures; actual inference accuracy and browser rendering must be checked locally. The original benchmark dataset was not present in the test copy, so its cases were not rerun.

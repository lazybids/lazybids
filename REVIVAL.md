# LazyBIDS revival plan

## What works today

The useful contract is one hierarchy for local and HTTP studies. A scan exposes metadata before voxel access. SimpleITK handles geometry and conversion, pandas handles events, and the server reuses the same reader. Keep that small stack. A separate frontend service or new database would add operational work without addressing the current failures.

The branch tests synthetic examples. These are engineering fixtures, without participant data or formal BIDS certification. A three-slice DICOM test exercises a single series. Clinical interoperability, mixed series and real-world anonymisation remain unverified.

## Recommended sequence

1. **Ship a compatible pair.** Review the new Python floor and the changed catalogue deletion semantics. Publish the core first after testing wheels on supported Python versions. Replace the UI's sibling path with the released core, regenerate its lock and repeat the Chromium test from installed wheels. Keep a clean-install smoke test in both repositories. Roll back by reinstalling the previous pair and retaining the catalogue and data directories.
2. **Protect study data before shared use.** The app currently accepts server paths, has no user access model and allows broad CORS. Keep it local with trusted data. Define allowed dataset roots, check resolved files including links, restrict origins, add authentication and per-dataset permissions, and stop exposing absolute paths. Review HTML rendering of metadata and add import quotas. Test with two users and disjoint datasets. Keep removal from the catalogue separate from file deletion.
3. **Measure and improve lazy access.** Dataset.from_api makes two initial requests, three per subject and two per session. A study with 100 participants and two visits each takes 702 metadata requests before the first image. Measure request count, transferred bytes, peak memory and first-view time on generated 1, 10 and 100-subject studies. Start with one paginated subject summary and fetch visits on demand. Require constant initial request count and zero image downloads before scan access. Invalidate the server cache when a study changes.
4. **Broaden BIDS coverage with fixtures.** Run the BIDS validator on versioned examples. Add inheritance, missing values, multi-echo, diffusion gradients and representative electrophysiology sidecars. Document unsupported formats, test read/write equivalence and keep real OpenNeuro checks opt-in with a pinned snapshot. Preserve unknown metadata. Avoid promising DICOM conversion until orientation, series selection and de-identification are tested.
5. **Improve daily use.** Show progress and actionable import errors, give empty studies clear states, and make scan selection explicit so opening a visit does not load every volume. Test keyboard navigation and a large study with a researcher. Prioritise further features from those observations.

## Maintenance

Keep fast offline tests on every change and run the paired browser flow for UI changes. Track library and UI coverage separately. Group dependency updates by subsystem. Review major upgrades against the same datasets before merging. Treat a failed voxel, geometry or source-preservation assertion as a release blocker.

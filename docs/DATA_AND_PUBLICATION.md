# Data and publication scope

## Data inventory

- `data/point3.mat`, `point4.mat`, `point5.mat`: legacy planar routing inputs
  with 20, 10 and 30 points, respectively. Arrays contain coordinates, visit
  order, route breaks and deadlines. `point3.mat` additionally stores a numeric
  distance matrix.
- `data/point3.npz`: legacy numeric companion artifact, not read by the runner.
- `data/TPF.mat`, `normalize.mat`, `debug_igd.mat`: numeric reference, normalization
  and debugging arrays used by historical IGD analysis. MATLAB cells contain
  numeric arrays rather than personal records.
- Tracked `results/`: historical numerical fronts, CSV summaries and generated
  route/Pareto figures. Newly generated runs are ignored by Git.

No original generator, source-paper identifier or documented mapping from the
six archived experiment IDs to the three runnable instances was available in
the reviewed repository. These inputs are therefore described as legacy
research artifacts, without claiming verified synthetic generation, external
benchmark equivalence or independently established reference fronts.

## Privacy review

The review scanned published Git history and the final tree with Gitleaks
v8.30.1 default rules and inline suppression disabled. No credentials were
detected. Historical MAT/NPZ blobs were decoded and checked for numeric content;
text content and image metadata were checked for contact information. A
contact-like byte sequence inside compressed PNG pixels was verified to be a
false positive, not an embedded address.

Private email metadata was replaced with non-personal noreply addresses in the
public history, preserving author names. The original research repository and
its objects are retained separately as a private archive. This publication has
no credential allowlist exceptions. Automated checks cannot prove the absence
of every kind of sensitive information.

Keep credentials, private inputs and source documents outside this repository.
The ignore file covers environment files and common key formats, but ignoring
a file does not remove an older committed copy. Scan history as well as the
working tree before publishing future inputs. Do not commit raw scanner output
or private identity maps.

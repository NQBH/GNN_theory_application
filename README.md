# Graph Neural Networks — revised mathematical report and computational companion
Open GNN_Theory_and_Applications.pdf. The standalone GNN_Theory_and_Applications.tex already includes the bibliography and figures. The modular source is report/GNN_Complete_Report.tex, with report/references.bib; figures are drawn in TeX. Treat the PDF as the typeset edition, not the machine-checkable proof of its claims.

## Build the report
Install TeX Live with latexmk, pdfLaTeX, BibTeX and the packages named in the preamble. In a clean directory with the standalone source, run:
```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error GNN_Theory_and_Applications.tex
```
Alternatively, from the extracted package:
```sh
(cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error GNN_Complete_Report.tex)
```
No supplementary figures or network access are needed to compile. The source-assembly script work/build_release.py (Python/PyMuPDF) documents the production of the combined source; build-directory and TeX metadata can change file hashes between environments without changing pages.

## Run the checks
Core: Python 3 and NumPy plus a C compiler with the tested C23 features, and C++ with the C++26 features used by the examples. No model training, GPU or remote data are needed for the following:
```sh
(cd report/code && python3 -B verify.py)
python3 -B verification/check_new_arguments.py
sha256sum -c SHA256SUMS.txt
```
Exact compiler flags, software versions and the list of checks are in report/code/README.md, record/code.md and record/code_run.txt. For the separate ESOL computation, follow report/code/ESOL_README.md to obtain the public CSV by fixed revision and verify its digest. RDKit is required for that stage. Run both commands there; the successor's replay outputs and hashes are in record/apps*. A second implementation, verification/check_esol_independent.py, takes the pinned CSV and report/code/esol_floor_results.json as its two arguments.

## Read the evidence
Start with GNN_Revision_Notes.md for the scientific changes and GNN_Repair_Prompt.md for the reusable prompt. Look up each final statement and proof in record/Statement_and_Proof_Register.csv, and each inline/display expression in record/Formula_Register.csv. For table rows and claims in prose, use record/Source_Line_Register.csv and record/Prose_Register.csv. The modular filename/line pair is the authoritative locator. Current subject assessments (record/*.md), the historical referee evidence IDs and record/Review_Crosswalk.csv explain the individual dispositions. The expression register links repeated notation to the argument it belongs to; where identical expressions occur several times, previous occurrence IDs are candidates, not evidence of unique ancestry. Scientific novelty is assessed for claims, not for each occurrence of a symbol.

Only the reviewed predecessor's evidence (under record/prior_review) and a source/code diff are retained here as historical material; neither purports to verify altered statements. The complete predecessor archives remain identifiable by the hashes in record/INPUTS.json. The indexing scripts in work/ use the unmodified predecessor zip in baseline/received/ and its unzipped referee evidence in baseline/referee/; they are not required to compile or run the release.

Scientific checks were performed by models and executed programs, not by an external human referee or proof assistant. Bounded arithmetic tests do not prove an unbounded statement, and a passage check is not a proof of an entire external article. Open source-version and priority obligations are recorded in record/STATE.md. Author information and disclosures were carried forward as supplied.

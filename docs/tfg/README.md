# Thesis and defense

This folder publishes the revised Spanish thesis **Análisis de ECGs con grandes modelos de lenguaje: aplicación al síndrome de Brugada**, its defense, and the accompanying LaTeX sources and assets.

| Deliverable | File | Source |
| --- | --- | --- |
| Revised thesis, 81 pages | [Thesis PDF](memoria/TFG_Alejandro_Moris_Lara_FINAL.pdf) | [memoria/main.tex](memoria/main.tex) |
| Defense, 48 slides | [Defense PDF](defensa/Defensa_TFG.pdf) | [defensa/main.tex](defensa/main.tex) |
| PowerPoint with speaker notes | [Defense PPTX](defensa/Defensa_TFG.pptx) | Same Beamer sources and [export script](defensa/export_powerpoint.mjs) |
| Speaker guide | [Guide PDF](defensa/Guion_defensa.pdf) | [defensa/guion.tex](defensa/guion.tex) |

The PowerPoint represents the PDF pages as 3840 × 2160 images, with speaker notes. Edit the Beamer sources to change slide text and figures. The deck contains 39 presentation slides, one approximate-budget support slide after the thank-you page, two reference pages, and six experimental-prompt support slides at the very end. A metrics slide immediately after LOOCV uses a hypothetical 90-negative/10-positive patient pictogram array using a downloaded Health Icons graphic to show how high overall accuracy can coexist with missing every positive. It introduces balanced accuracy and positive-class F1, then highlights sensitivity as the proposed triage priority while monitoring false alarms. Definitions, formulas and sources are preserved in the speaker notes. The illustration is not an experimental result or a prevalence estimate. Only the objectives and outline slides use top-aligned content, while the remaining standard frames retain vertical centering. The rehearsal timings sum to 18 minutes and 10 seconds; the route retains its historical `18min` identifier. The budget is divided into personnel, compute, and materials subtables, with a separate total. Academic supervision is excluded. The base of EUR 6,832 plus EUR 683 in contingency gives an approximate economic allocation of EUR 7,515. Recorded times remain visible, while detailed assumptions are kept in the notes and [budget provenance](defensa/BUDGET.md).

The prompt slides reproduce the four packaged templates in full: both system messages, the morphological task across three pages, and the clinical task across two pages. The original English wording, `{lead}` placeholder, Markdown fences, and JSON schemas are preserved. Speaker notes explain the substitution of V1 and the sequence of K labelled demonstrations followed by the unlabelled query. [Prompt provenance](defensa/data/prompt_provenance.json) records the template paths, hashes, and slide mapping. These support slides do not extend the main rehearsal route.

The three individual scenario introduction slides display “Resultados” in the upper-left corner to identify the results section. The scenario overview retains its existing layout. The domain-change block presents ICL with simulator examples, the CNN without adaptation, the domain-adaptation explanation, and adaptation results in balanced accuracy and F1. The initial ICL curve omits HUCA demonstrations. The complete three-curve comparison appears in the clinical block, after the main clinical comparison.

The simulator slide enlarges the example tracing inside a compact box, retains the green header and original diagram typography, and uses larger RBBB, ST and TWI labels. Its arrow meets the midpoint of the example box. The editable vector source is [gaussian_generator_enlarged.tex](defensa/assets/gaussian_generator_enlarged.tex), with source hashes and crops in the [derivative provenance](defensa/data/presentation_figure_derivatives.json).

The limitations slide focuses on the limited HUCA cohort without external validation and the input restricted to a rendered central V1 beat. It pairs an exterior hospital photograph with a precordial-lead illustration highlighting V1; [visual credits and adaptations](defensa/assets/referencias_visuales/README.md) document both resources. The former interpretation and open-weights blocks have been removed from that slide.

## Compile the sources

Install Tectonic or a TeX distribution with XeLaTeX and latexmk. Run the following commands from the repository root.

For the thesis:

```powershell
cd docs/tfg/memoria
tectonic main.tex
```

This produces `main.pdf`; the supplied final thesis PDF is preserved separately. Times New Roman is used when available, with TeX Gyre Termes as the alternative.

For the defense and speaker guide:

```powershell
cd docs/tfg/defensa
python build.py --compile
```

The helper accepts `--compiler PATH` for Tectonic and also detects latexmk with XeLaTeX. It writes intermediate files to `.build/` and replaces the local defense and guide PDFs. Georgia is used when available, with TeX Gyre Termes as the alternative. Microsoft fonts are not redistributed. Tectonic may download LaTeX packages on its first run.

The defense can also be compiled directly with `tectonic main.tex`. Its LaTeX content is in `content.tex`, its theme in `tema-uniovi.sty`, and its metadata and metrics in `metadata.tex` and `metrics.tex`. The theme adapts the University of Oviedo identity manual; it is not an officially approved Beamer template.

`slides.json` preserves the structured slide content and notes. `python build.py --generate` regenerates the TeX sources and overwrites direct edits to them. Ordinary compilation does not regenerate those sources. The optional `python validate.py` requires pypdf and pypdfium2.

To export the compiled defense PDF to PowerPoint:

```powershell
node export_powerpoint.mjs
```

This requires Node.js, Poppler (`pdftoppm`), and `@oai/artifact-tool`. `PDFTOPPM` can specify the executable path; `ARTIFACT_TOOL_MODULE` can specify the module's `dist/artifact_tool.mjs` file. An optional positional argument specifies the output PPTX path.

## Publication provenance

The initial deliverables and source snapshot were copied from the local `thesis/revision_nahuel/memoria/` and `thesis/revision_nahuel/defensa/` working trees. The selected thesis is the 81-page revised PDF, as explicitly requested. On 28 November 2026, the defense and guide were rebuilt and the PowerPoint re-exported to add the approximate-budget support slide, subsequently organized into subtables, and a metrics explanation after LOOCV. On 29 November 2026, six prompt support slides were added and placed at the very end, after the budget and references, and the defense, guide, and PowerPoint were rebuilt. On 30 November 2026, academic supervision was removed from the budget, the 10% contingency was recalculated, and the defense, guide, and PowerPoint were rebuilt. The former slide 32 with Gemma confusion matrices under domain change was then removed, and the defense and guide were renumbered and rebuilt with a new PowerPoint export. The thesis is preserved. [SHA256SUMS](SHA256SUMS) records the current deliverable hashes. Recompilation uses the included source snapshot and local fonts and packages, and may differ from the supplied documents.

Both main documents were compiled with Tectonic 0.17.0 before initial publication. The current thesis and defense contain 81 and 48 pages respectively. The label-distribution slide, the former slide 27 on balanced-context ICL transfer, and the former slide 32 with Gemma confusion matrices under domain change have been removed from the defense. The experimental-design diagram places VLM/ICL above CNN, with its editable Draw.io source retained; the PDF uses vector outlines for the figure text. The printed author name is Alejandro Morís Lara. Image captions and figure numbers are omitted from the slides, with source credits retained in speaker notes and attribution records. The footer uses continuous slide numbers through the budget, references, and prompts. Other numerical results retain their content.

The sources include chapters, appendices, front matter, generated tables, bibliography text, themes, and figure assets. Local review mappings, alternative proposals, temporary builds, and duplicate thesis PDFs are excluded.

The [defense aggregate snapshot](defensa/data/results_snapshot.json) and [numeric provenance](defensa/data/numeric_provenance.json) trace displayed metrics to `outputs/final_results_tfg/loocv/`. These copies and figures are presentation artifacts; canonical experimental results remain in `outputs/final_results_tfg/`. See [public figure and table provenance](../results.md). No clinical recordings, patient-level predictions, weights, or full experiment outputs are included.

Third-party visual credits are preserved in [the asset attribution file](defensa/assets/referencias_visuales/README.md). Repository and third-party rights remain as described in [LICENSE](../../LICENSE).

The Grad-CAM explanation preserves the original three-panel synthetic V1 example from the canonical experiment. It uses the same original high-resolution tracing for a sharper signal and axes, with the recorded heatmap and its spatial registration preserved. The experimental-design diagram uses the same light-green sample headers as the standalone model diagrams, HUCA and evaluation. Dataset-panel crops have equal widths and symmetric artwork bounds to center their counts.

The new transfer figures are rebuilt with `uv run --no-sync python docs/tfg/defensa/render_transfer_evidence.py` from the included aggregate snapshot. This requires the project package and Matplotlib. [Transfer evidence](defensa/data/transfer_evidence.json) records source hashes, selected rows, and figure hashes. With standard simulator demonstrations, K=4 yields only negative predictions; K=32 detects 4.3% of positive cases. Confusion counts pool three repeated evaluations of the same cohort. These findings do not describe clinical demonstrations.

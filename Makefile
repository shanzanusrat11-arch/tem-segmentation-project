.PHONY: all data emps hrtem co3o4 database pipeline check clean
all: database

data: emps hrtem co3o4
emps:
	python scripts/download_emps.py
hrtem:
	python scripts/download_hrtem.py
co3o4:
	python scripts/download_co3o4.py
database: data
	python scripts/check_hrtem.py
	python scripts/create_database.py
pipeline: all
	python src/tensors.py
check:
	python src/check_tensors.py
clean:
	rm -f Data/Database/microscopy.db data/inputs/*.safetensors data/inputs/manifest.json

.PHONY: submission train report reproduce hrtem-audit
submission: pipeline
	python src/check_tensors.py
	$(MAKE) train
	$(MAKE) analyze
	$(MAKE) report
train:
	python src/train_report.py
report:
	python analysis/build_phase1_report_data.py
	python analysis/build_report_data.py
	test -s artifacts/phase1_report_data.json
	test -s artifacts/report_data.json
	typst compile report.typ report.pdf
	test -s artifacts/results.json && test -s report.pdf
reproduce: pipeline
	python src/check_tensors.py
	python src/reproduce_archived_predictions.py
	$(MAKE) analyze
	python analysis/build_phase1_report_data.py
	python analysis/build_report_data.py
	test -s artifacts/phase1_report_data.json
	test -s artifacts/report_data.json
	typst compile --input mode=archive report.typ report-archived.pdf
	test -s report-archived.pdf
hrtem-audit: hrtem
	python scripts/check_hrtem.py

.PHONY: analyze
analyze:
	python experiments/hrtem_combined_evaluation/analysis/analyze_results.py
	python experiments/hrtem_combined_evaluation/analysis/hrtem_figures/make_figures.py
	python experiments/multidomain_finetuning/analysis/analyze_results.py
	python experiments/multidomain_finetuning/analysis/analyze_uncertainty.py
	python experiments/multidomain_finetuning/analysis/make_figures.py
	python experiments/multidomain_finetuning/analysis/make_qualitative_figures.py
	python analysis/build_report_data.py
	test -s artifacts/report_data.json

.PHONY: presentation

presentation:
	python analysis/build_phase1_report_data.py
	python analysis/build_report_data.py
	test -s artifacts/phase1_report_data.json
	test -s artifacts/report_data.json
	typst compile --root . presentation/slides.typ presentation/slides.pdf
	test -s presentation/slides.pdf

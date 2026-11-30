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
	$(MAKE) report
train:
	python src/train_report.py
report:
	typst compile report.typ report.pdf
	test -s artifacts/results.json && test -s report.pdf
reproduce: pipeline
	python src/check_tensors.py
	python src/reproduce_archived_predictions.py
	typst compile --input mode=archive report.typ report-archived.pdf
	test -s report-archived.pdf
hrtem-audit: hrtem
	python scripts/check_hrtem.py

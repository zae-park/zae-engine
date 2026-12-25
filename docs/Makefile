PYTHON ?= python
CHANNEL ?= dev

.PHONY: help html multi clean
help:
	@echo "make html or make multi: strict bilingual build"
	@echo "make clean: remove generated build files"

html multi:
	$(PYTHON) build_docs.py --channel $(CHANNEL)

clean:
	$(PYTHON) -c "import shutil; shutil.rmtree('build', ignore_errors=True)"

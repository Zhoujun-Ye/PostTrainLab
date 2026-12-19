MAIN := main
BUILD_DIR := build

.PHONY: all watch clean distclean publish

all:
	latexmk $(MAIN).tex

publish: all
	cp $(BUILD_DIR)/$(MAIN).pdf PostTrainLab.pdf

watch:
	latexmk -pvc $(MAIN).tex

clean:
	latexmk -c

distclean:
	rm -rf $(BUILD_DIR)

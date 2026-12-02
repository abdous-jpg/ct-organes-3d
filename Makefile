.PHONY: donnees modeles rapide experience

donnees:
	python3 src/donnees.py

modeles:
	python3 src/modeles.py

rapide:
	python3 src/experience.py --rapide

experience:
	python3 src/experience.py

.PHONY: generate transform app


generate:
python src/01_generate.py --config config.yaml --outdir data/raw $(OPTS)


transform:
python src/02_transform.py


app:
streamlit run src/03_streamlit_app.py
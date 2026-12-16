# AI-Powered Forest Monitoring and Deforestation Detection

Detects forest loss between two satellite images and compares a lightweight model
(MobileNetV3-Small) with a heavy one (ResNet50) on accuracy, size and training CO2.

Dataset: EuroSAT RGB (27,000 Sentinel-2 images, 10 classes), downloaded by train.py.
Reference list: https://github.com/antoinebcx/flora-datasets (EuroSAT is not on it).

## 1. Train (Google Colab, Runtime > T4 GPU)
Upload forest-monitor.zip, then run:

    !unzip forest-monitor.zip
    %cd forest-monitor
    !pip install -q codecarbon
    !python train.py
    !zip -r artifacts.zip artifacts

Download artifacts.zip and unzip it into this folder.

## 2. Run locally
    pip install -r requirements.txt
    streamlit run app.py

## 3. Deploy (Streamlit Community Cloud)
1. Push this folder, including artifacts/, to a GitHub repo. resnet50.pt is near 95 MB:
   upload with git (not the web page), or leave it out and deploy MobileNet only.
2. At share.streamlit.io choose Create app, pick the repo, main file app.py.
3. Optional LLM report: in app Secrets add ANTHROPIC_API_KEY = "your key" (paid API).
   Never commit the key.

## Limitations
- Images must be aligned, same area and season, about 10 m per pixel (Sentinel-2
  true colour, e.g. from Copernicus Browser). Google Maps screenshots will mislead it.
- Results are per 640 m tile, so small clearings are missed.
- EuroSAT is European land cover; accuracy on Indian forests is untested.
- CO2 figure is a user-set assumption, not a measurement. Cite a source for it.
- The demo scene is simulated from test tiles.

## Area risk tab
Uses Open-Meteo (weather) and GBIF (species records). Fire score and health risks are
simple rules written for this project and are not validated. GBIF trends compare each
species' share of records in 2016-20 and 2021-25; observer habits affect them.

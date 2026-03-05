# FINAL RECAP

Structure:
- deepface/
- minifasnet/
- mediapipe/

Each tool folder contains: notebook, metrics, plots, results.

Notes:
- Dataset metrics/plots come from recomputed summaries and regenerated ROC/CM.
- CASIA pattern column was removed from detailed CSVs as requested.
- CPU timing files are included in each tool/metrics/cpu_inference.csv.
- Current CPU timing run sizes: deepface=300 images, minifasnet=1000 images, mediapipe=1000 images from test/test.
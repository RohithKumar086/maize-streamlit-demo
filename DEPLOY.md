# Deploying the maize drought demo on Streamlit Community Cloud (free)

## 1. Put the model on Hugging Face (one time)
1. Open the Kaggle notebook **maize-demo-model** -> **Output** tab -> download `vit_single_full.pt` (172 MB).
2. Open https://huggingface.co/Rohith086/maize-vit-demo (log in as Rohith086).
3. **Files and versions** -> **+ Add file** -> **Upload files** -> drop `vit_single_full.pt` -> **Commit**.
   The file name must stay exactly `vit_single_full.pt`.

## 2. Put this folder on GitHub
Make a new public repo (for example `maize-streamlit-demo`), then upload everything in this folder:
`streamlit_app.py`, `requirements.txt`, `src/`, `samples/`, `.streamlit/`, `.gitignore`.
(On github.com: **Add file** -> **Upload files** -> drag the files and folders in -> **Commit changes**.)
Do NOT upload the .pt file to GitHub (it is over GitHub's 100 MB limit).

## 3. Deploy
1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** -> **Deploy a public app from GitHub**.
3. Repository: your new repo · Branch: `main` · Main file path: `streamlit_app.py`.
4. **Advanced settings** -> Python version **3.11** -> Save.
5. **Deploy**. The first build takes 5-10 minutes (it installs PyTorch).
   You get a link like `https://<name>.streamlit.app`.

## Notes
* Tab 1 (growth method) works even before the model is uploaded. Tab 2 loads the ViT the first time someone clicks
  **Predict + Grad-CAM** (about 1 minute), then it is cached.
* The app goes to sleep after a few days without visitors; opening the link and clicking **Wake up** restarts it.
* Run locally instead: `pip install -r requirements.txt` then `streamlit run streamlit_app.py`
  (put `vit_single_full.pt` next to `streamlit_app.py` to skip the download).

# IFMIS & Budgetary Control Dashboard (LREB counties)
# This is to see if IFMIS really has an impact on the data sets


Files: app.py, requirements.txt, IFMIS_LREB_Quarterly_Data.xlsx (keep all three together).

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Deploy free: upload the three files to a GitHub repo, then go to share.streamlit.io,
choose the repo, set the main file to app.py, and deploy.
Note: the workbook is public if the repo is public. Check the Streamlit plan for private repos.

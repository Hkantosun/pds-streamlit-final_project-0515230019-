# Will this visitor buy? - Online Shoppers Purchasing Intention

Term project for **Programming for Data Science**: an interactive Streamlit app that walks through a full classification workflow (data overview, visualization, pre-processing, feature importance, model training and prediction).

- **Student:** Hakan Tosun
- **Student number:** 0515230019
- **App link:** https://pds-hakan-tosun-0515230019.streamlit.app/

## Dataset

- **Name:** Online Shoppers Purchasing Intention Dataset
- **Creators:** C. Okan Sakar, Yomi Kastro
- **Source:** UCI Machine Learning Repository - https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- **License:** CC BY 4.0
- **Size:** 12,330 rows x 18 columns
- **Each row:** one browsing session of a visitor on an online store.
- **Target:** `Revenue` - whether the session ended with a purchase (True / False).
- **Predictors:** 17 variables (10 numeric, 7 categorical) describing pages visited, time spent, bounce/exit rates, page values, month, visitor type, etc.

The file is stored in `data/online_shoppers_intention.csv`.

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## References

- Sakar, C.O., Polat, S.O., Katircioglu, M., Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31, 6893-6908.
- Streamlit documentation - https://docs.streamlit.io
- scikit-learn documentation - https://scikit-learn.org

## AI Use Statement

_To be completed: which AI tool was used, for which parts, and how the output was checked._

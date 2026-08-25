import urllib.request, os, sys

HERE_F = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE_F, 'telco-churn.csv')
# 已验证存在的镜像仓库（IBM 原仓库已 404，改用这些）
SOURCES = [
    ('raw', 'https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv'),
    ('raw', 'https://raw.githubusercontent.com/dsrscientist/dataset1/master/Telco-Customer-Churn.csv'),
    ('raw', 'https://raw.githubusercontent.com/dhairyasaigal/CustomerChurn/main/WA_Fn-UseC_-Telco-Customer-Churn.csv'),
    ('raw', 'https://raw.githubusercontent.com/vindyfp/Exploratory-Data-Analysis-Telco-Customer-Churn-/main/WA_Fn-UseC_-Telco-Customer-Churn.csv'),
    ('jsd', 'https://cdn.jsdelivr.net/gh/alexeygrigorev/mlbookcamp-code@master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv'),
]

for kind, url in SOURCES:
    try:
        print(f'[try {kind}] {url}')
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        data = urllib.request.urlopen(req, timeout=35).read()
        if len(data) > 100000:
            open(OUT, 'wb').write(data)
            print(f'OK  bytes={len(data)}  saved={OUT}')
            sys.exit(0)
        else:
            print(f'  too small ({len(data)}), skip')
    except Exception as e:
        print(f'  FAIL {type(e).__name__}: {str(e)[:100]}')
print('ALL_SOURCES_FAILED')

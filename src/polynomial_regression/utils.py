import pandas as pd 

from pathlib import Path

dir = Path().absolute()

def load_data():

    data_path = dir / "src/data/kc_house_data.csv"

    if(not data_path.exists()):
        raise FileNotFoundError("this file is not found in : " , data_path)

    df :pd.DataFrame = pd.read_csv(data_path)

    
    X = df[["sqft_living"]].to_numpy(dtype=float)  # shape: (n, 1)
    y = df[["price"]].to_numpy(dtype=float)        # shape: (n, 1)

    return X, y



    


if __name__ == "__main__":
    print(load_data())
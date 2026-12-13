
from data_no_duplicates import load_dataset
from forest import main
from pathlib import Path
import pandas as pd

'''
AI Declaration: Usage Level 1: AI was only used to check the code bevore running the long grid search, it recommended not 
using 5000 trees as this would indcrease copmutation time by roughly 4 times.

Used Model: ChatGPT G with highest reasoning
Last use: 02.12.26 23:29h
'''

if __name__ == "__main__":

    #load images once
    dataset = load_dataset()

    #numbers to investigate
    n_estimators_list = [1,25,50,100,200,500,1000]
    max_depth_list = [4,6,8,12,16,20,None]
    min_sample_leafs = [1,2,5,10,20]
    all_results = []
    '''n_estimators_list = [1]
    max_depth_list = [4]
    min_sample_leafs = [1]
    all_results = []'''


    #setup CSV file before starting the loops
    results_dir = (
        Path(__file__).resolve().parents[2] / "results" / "random_forest"
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "forest_grid_results.csv"

    for n in n_estimators_list:
        print(f"\nEvaluating Random Forest with {n} trees")
        for q in max_depth_list:
            print(f"\nEvaluating Random Forest with {q} max depth")
            for p in min_sample_leafs:
                print(f"\nEvaluating Random Forest with {p} minimum sample leaf ")

                results = main(
                    n_estimators=n,
                    max_depth=q,
                    min_samples_leaf=p,
                    dataset=dataset
                )

                all_results.append(results)

                #save CSV after every completed experiment
                df = pd.DataFrame(all_results)
                df.to_csv(csv_path, index=False)

    print("\nGrid search complete!")
    print(f"Saved {len(df)} experiments")

    #find best config
    best = df.loc[df["macro_f1"].idxmax()]

    print("\nBEST PARAMETERS:")
    print(best[["n_estimators","max_depth","min_samples_leaf","validation_accuracy","macro_f1"]])

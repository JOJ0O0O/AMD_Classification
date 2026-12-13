from data_no_duplicates import load_dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (f1_score, classification_report, ConfusionMatrixDisplay)
import matplotlib.pyplot as plt 
from pathlib import Path
import time

'''
AI Declaration: Usage Level 1: AI was used to debug the syntax of this code since we struggled to include the correct 
function names and variables from "data_no_duplicates.py".

Used Model: ChatGPT G without reasoning
Last use: 1.12.26 16:08h
'''

def main(n_estimators = 100, max_depth = 8, min_samples_leaf = 5, dataset = None):
    if dataset is None:
        dataset = load_dataset()

    #load images again
    X_train, y_train, X_valid, y_valid, class_names = dataset

    #check benchmarks 
    start = time.perf_counter()
    #create ensemble of 100 trees
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf= min_samples_leaf,
        bootstrap=True,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    )

    #train all 100 trees
    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start
    #combine predictions from all trees
    predictions = model.predict(X_valid)

    print("\nRESULTS")
    print("Training accuracy:", model.score(X_train, y_train))
    print("Validation macro F1:", f1_score(y_valid, predictions, average="macro"))

    print("\nClassification report:")
    print(classification_report(y_valid, predictions, labels=list(range(len(class_names))), target_names=class_names, zero_division=0))
    
    print(f"Training took {training_time:.2f} seconds")

    #create a subfolder for results if not already existent
    results_dir = (
        Path(__file__).resolve().parents[2]
        / "results"
        / "random_forest"
        / f"n_estimators_{n_estimators}"
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    # Unique filename for each parameter combination
    filename = f"n{n_estimators}_depth{max_depth}_leaf{min_samples_leaf}"

    #save confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_valid,
        predictions,
        labels=list(range(len(class_names))),
        display_labels=class_names,
        cmap="Blues"
    )

    plt.tight_layout()
    plt.savefig(results_dir / f"forest_confusion_matrix_{filename}.pdf")
    plt.close()

    #save shit in a dict to create a csv file 
    results = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "training_accuracy": model.score(X_train, y_train),
        "validation_accuracy": model.score(X_valid, y_valid),
        "macro_f1": f1_score(y_valid, predictions, average="macro"),
        "training_time_seconds": training_time
    }

    report = classification_report(y_valid, predictions, labels = list(range(len(class_names))), 
                                   target_names=class_names, output_dict=True,zero_division = 0)
    
    #add classification report metrics as columns
    for category in class_names + ["macro avg", "weighted avg"]:
        for metric in ["precision", "recall", "f1-score", "support"]:
            column = f"{category}_{metric}".replace(" ", "_").replace("-", "_")
            results[column] = report[category][metric]

    return results

if __name__ == "__main__":
    main()
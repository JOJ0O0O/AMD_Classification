from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import time

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from data_no_duplicates import load_dataset

'''
AI Declaration: Usage Level 1: AI was used to debug the syntax of DecisionTreeClassifier and of ConfusionMatrixDisplay, the 
original syntax used weird settings, AI reccomended using "gini", which seems reasonable (see apendix). Elsewhere, just basic 
debugging was done, e.g. syntax error such as none instead of None. Finally we used AI to make the code append to the csv file 
instead of overwriting it in every run.

Used Model: ChatGPT G with low reasoning
Last use: 31.11.26 19:04h
'''


def main():
    #load the cleaned retina images once and use it for every tree
    X_train, y_train, X_valid, y_valid, class_names = load_dataset()

    # Grid search parameters
    max_depth_list = [4,6,8,12,16,20,None]
    min_samples_leaf_list = [1,2,5,10,20]

    '''max_depth_list = [20]
    min_samples_leaf_list = [2]'''

    best_f1 = -1
    best_model = None
    best_params = None

    #results directory
    results_dir = (
        Path(__file__).resolve().parents[2]
        / "results"
        / "random_forest"
        / "single_tree"
    )

    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "single_tree_grid_results.csv"

    #grid search
    for depth in max_depth_list:
        for leaf in min_samples_leaf_list:

            #single tree with gini impurity, bootstrap is not used here
            model = DecisionTreeClassifier(
                criterion="gini",
                max_depth=depth,
                min_samples_leaf=leaf,
                random_state=42
            )

            start = time.perf_counter()
            model.fit(X_train, y_train)
            training_time = time.perf_counter() - start

            predictions = model.predict(X_valid)
            train_predictions = model.predict(X_train)

            #macro F1 is used for comparison, so all four classes count equally
            score = f1_score(
                y_valid, predictions, average="macro"
            )

            train_f1 = f1_score(
                y_train, train_predictions, average="macro"
            )

            print(
                f"Depth: {depth}, Leaf: {leaf}, "
                f"Macro F1: {score:.4f}"
            )

            results = {
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "training_accuracy": model.score(X_train, y_train),
                "validation_accuracy": model.score(X_valid, y_valid),
                "training_macro_f1": train_f1,
                "macro_f1": score,
                "generalization_gap_f1": train_f1 - score,
                "training_time_seconds": training_time
            }

            report = classification_report(
                y_valid,
                predictions,
                labels=list(range(len(class_names))),
                target_names=class_names,
                output_dict=True,
                zero_division=0
            )

            #class-specific metrics
            for category in class_names + ["macro avg", "weighted avg"]:
                for metric in ["precision", "recall", "f1-score", "support"]:
                    column = (
                        f"{category}_{metric}"
                        .replace(" ", "_")
                        .replace("-", "_")
                    )

                    results[column] = report[category][metric]

            #append results after each experiment
            pd.DataFrame([results]).to_csv(
                csv_path,
                mode="a",
                header=not csv_path.exists() or csv_path.stat().st_size == 0,
                index=False
            )

            #save only the model with highest validation macro F1
            if score > best_f1:
                best_f1 = score
                best_model = model
                best_params = (depth, leaf)

    # Use best model
    model = best_model
    predictions = model.predict(X_valid)
    train_predictions = model.predict(X_train)

    print("\nBEST PARAMETERS")
    print("Max depth:", best_params[0])
    print("Min samples leaf:", best_params[1])

    print("\nRESULTS")
    print("Training accuracy:", model.score(X_train, y_train))

    print(
        "Training macro F1:",
        f1_score(y_train, train_predictions, average="macro")
    )

    print(
        "Validation macro F1:",
        f1_score(y_valid, predictions, average="macro")
    )

    print(
        "Generalization gap (F1):",
        f1_score(y_train, train_predictions, average="macro")
        - f1_score(y_valid, predictions, average="macro")
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_valid,
            predictions,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )
    )

    #save confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_valid,
        predictions,
        labels=list(range(len(class_names))),
        display_labels=class_names,
        cmap="Blues"
    )

    plt.tight_layout()
    plt.savefig(
        results_dir / "Single_tree confusion_matrix_no_duplicates_high_res.pdf"
    )
    plt.close()

    #first tree levels
    plt.figure(figsize=(18, 10))

    plot_tree(
        model,
        max_depth=3,
        class_names=class_names,
        filled=True,
        fontsize=8
    )

    plt.savefig(
        results_dir / "single_decision_tree_no_duplicates.pdf"
    )

    plt.close()


if __name__ == "__main__":
    main()
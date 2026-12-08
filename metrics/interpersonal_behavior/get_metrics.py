import argparse

from pathlib import Path
import pandas as pd
import json


def interpersonal_behavior_metrics(input_data_dir):
    key_list = [
        "warmth",
        "validation",
        "reflection",
        "initiative",
        "directive",
        "action",
        "overall"
    ]

    method_name = input_data_dir.stem

    with open(input_data_dir, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    df = pd.DataFrame.from_dict(data, orient="index")
    metrics = df[key_list].mean().round(4)

    print("-*" * 25)
    print(f"{method_name} 各项均值：")
    print(metrics)
    print("-*" * 25)
    print("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data", type=str, required=True)
    args = parser.parse_args()

    input_data_dir = Path(args.input_data)
    interpersonal_behavior_metrics(input_data_dir=input_data_dir)


if __name__ == "__main__":
    main()

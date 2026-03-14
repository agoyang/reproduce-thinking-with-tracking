import os
import re
import json

NUM_FRAME = '16'


def get_single_score(result):
    response = result['response']
    gt = result['gt'][0]
    return response == gt


def get_score(parsed_result_file: str):
    overall_accuracies = list()
    with open(parsed_result_file, "r") as f:
        for l in f:
            l = json.loads(l)
            overall_accuracies.append(get_single_score(l))

    return sum(overall_accuracies), len(overall_accuracies)


def get_result_file_dict(results_dir):
    results_dict = dict()

    if not os.path.exists(results_dir):
        return results_dict

    type_dirs = os.listdir(results_dir)
    for type_dir in type_dirs:
        type_dir = os.path.join(results_dir, type_dir)
        frame_dirs = [os.path.join(type_dir, d) for d in os.listdir(type_dir)]
        results_dict[type_dir] = {d: os.listdir(d) for d in frame_dirs}

    return results_dict


def get_result_file_list(results_dir):
    result_file_dict = get_result_file_dict(results_dir)

    result_file_paths = list()
    for type_dir, frame_dirs in result_file_dict.items():
        for frame_dir, result_files in frame_dirs.items():
            for result_file in result_files:
                result_file_path = os.path.join(frame_dir, result_file)
                result_file_paths.append(result_file_path)
    return result_file_paths


def main():
    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "pandas is required for src/get_categorized_score.py. "
            "Install it or use the lightweight seed2_tomato.score script instead."
        ) from exc
    
    # read in parsed results
    parsed_result_files = get_result_file_list('parsed_results')
    data = dict()
    for parsed_result_file in parsed_result_files:

        split_file_path = parsed_result_file.split(os.sep)
        match = re.match(r"(?:shuffle_)?(.*)\+(.*)", split_file_path[1])
        if not match:
            raise ValueError(f"Unexpected result path format: {parsed_result_file}")
        reason_type, demo_type = match.groups()
        num_frame = split_file_path[2]
        model = split_file_path[3].rsplit('.', 1)[0]
        score, count = get_score(parsed_result_file)

        data[(reason_type, demo_type, num_frame, model)] = (score, count)

    # turn dict into dataframe
    df = pd.DataFrame.from_dict(data, orient='index', columns=['Score', 'Count'])
    df.index = pd.MultiIndex.from_tuples(df.index, names=['ReasonType', 'DemoType', 'NumFrame', 'Model'])

    # filter result for main table
    print("filter result for main table")
    df_filtered = df[df.index.get_level_values('NumFrame') == NUM_FRAME]
    grouped = df_filtered.groupby(['ReasonType', 'Model']).agg({'Score': 'sum', 'Count': 'sum'})
    grouped[f'Score_per_Count_{NUM_FRAME}_Frames'] = grouped['Score'] / grouped['Count']
    print(grouped[[f'Score_per_Count_{NUM_FRAME}_Frames']])
    print()

    # filter result for demonstration types
    print("filter result for demonstration types")
    demo_grouped = df_filtered.groupby(['DemoType', 'Model']).agg({'Score': 'sum', 'Count': 'sum'})
    demo_grouped[f'Score_per_Count_{NUM_FRAME}_Frames'] = demo_grouped['Score'] / demo_grouped['Count']
    print(demo_grouped[[f'Score_per_Count_{NUM_FRAME}_Frames']])
    print()

    # filter result for models
    print("filter result for models")
    model_grouped = df_filtered.groupby(['Model']).agg({'Score': 'sum', 'Count': 'sum'})
    model_grouped[f'Score_per_Count_{NUM_FRAME}_Frames'] = model_grouped['Score'] / model_grouped['Count']
    print(model_grouped[[f'Score_per_Count_{NUM_FRAME}_Frames']])
    print()

if __name__ == "__main__":
    main()

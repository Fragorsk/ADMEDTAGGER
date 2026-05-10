import os
import re
import json
import pandas as pd


def retrieve_tags_from_json_old(input_filename, output_filename):
    f = open(input_filename)
    data = json.load(f)
    results = {
        "label": [],
        "text": []
    }

    for sample in data:
        print(sample.keys())
        labels = list(sample.keys())[2:-5]
        print(labels)
        break
        for label in labels:
            if type(sample[label]) is list:
                for item in sample[label]:
                    results["label"].append(item["labels"][0])
                    results["text"].append(item["text"])

    results_pd = pd.DataFrame(results)
    print(results_pd)
    # results_pd.to_csv(output_filename, sep=";", columns=["label", "text"], index=False)
    f.close()


def retrieve_tags_from_labelstudio(input_filename, output_filename):
    # No of columns 3n + 9, where n - number of tags
    clinical_category = input_filename.split("_")[0]
    input_df = pd.read_csv(input_filename, delimiter=",", header=0)
    no_tags = (len(input_df.columns) - 9) // 3
    results_dict = {"text": [], "label": []}

    if clinical_category == 'wywiad':
        annotation_columns, tag_ver_columns, tag_columns = input_df.columns[1:1+no_tags], input_df.columns[6+no_tags:6+2*no_tags], input_df.columns[-(1+no_tags):-1]
    else: # echo, patomorfology
        annotation_columns, tag_ver_columns, tag_columns = input_df.columns[-(1+no_tags):-1], input_df.columns[-(3+2*no_tags):-(3+no_tags)], input_df.columns[5:5+no_tags]

    for idx in input_df.index:
        for annotation_no, tag_ver, tag_no in zip(annotation_columns, tag_ver_columns, tag_columns):
        #     print(f"{annotation_no}, {tag_ver}, {tag_no}")
        # break
            if pd.isna(input_df[tag_no][idx]):
                # We detect an end of tags for this example
                if clinical_category == 'wywiad':
                    break
                else:
                    continue
            
            if input_df[tag_ver][idx] != "Poprawne":
                continue
            
            results_dict["text"].append(input_df[annotation_no][idx])
            results_dict["label"].append(input_df[tag_no][idx])

        # if idx > 30:
        #     break

    # print(results_dict["text"])
    # print(results_dict["label"])
    results_df = pd.DataFrame(results_dict)
    # print(results_df["label"])
    results_df.to_csv(output_filename, sep=";", columns=list(results_df.keys()), index=False)


def get_echo_tag_converter():
    tags_converter = {
        "Informacje techniczne dot. Badania (aparat, typ głowicy, jakość obrazowania, wpółpraca pacjenta)" : "INFORMACJE_TECHNICZNE",
        "Budowa ogólna (Położenie trzewi, Osierdzie, Spływy żylne, zgodność wiązań)": "BUDOWA_OGOLNA",
                 "Wymiary i kurczliwość / funkcja jam serca": "WKF_JAM_SERCA",
                 "Zastawki - budowa i funckja": "ZASTAWKI",
                 "Tętnica płucna i gałęzie – budowa i przepływy": "TETNICA_PLUCNA",
                 "Tętnice wieńcowe, aorta, cieśń": "TETNICE_WIENCOWE_AORTA_CIESN",
                 "ASD, VSD, PDA, inne przecieki i nieprawidłowe połączenia, inne patologie (guzy, skrzepliny itp)": "PATOLOGIE",
                 "Wyniki leczenia - implanty, protezy, łaty itd.": "WYNIKI_LECZENIA",
                 "Wniosek": "WNIOSEK"
    }

    return tags_converter


def prepare_for_tagging(input_filename, examples_filename, labels_filename):
    examples = pd.read_csv(input_filename, delimiter=";", header=0)

    tags_converter = get_echo_tag_converter()

    # print(examples)
    labels_dict = {"Label": [], "Text": []}
    in_context_examples = ""
    len_examples = len(examples.index)
    idx = 0
    while idx < len_examples:
        input_text = examples["Input text"][idx]
        example_rows = examples[examples["Input text"] == input_text].index
        
        in_context_examples += "Tekst wejściowy:\n"
        in_context_examples += input_text + " "
        tagging_output = "\n\nWyniki adnotacji:\n"

        for example_row in example_rows:    
            full_label = examples["Label"][example_row]
            label = tags_converter[full_label] 
            text = examples["Annotated text"][example_row]
            
            labels_dict["Label"].append(label)
            labels_dict["Text"].append(text)

            if pd.isna(text):
                continue

            tagging_output += label + ":\n" + text + "\n"
            idx += 1
        
        in_context_examples += tagging_output + "\n"

    # print(in_context_examples)
    f2 = open(examples_filename, "w")
    f2.write(in_context_examples)
    f2.close()

    labels_df = pd.DataFrame(labels_dict)
    labels_df.to_csv(labels_filename, sep=";", columns=list(labels_df.keys()), index=False)
    

def retrieve_incontext_example_tags(filename):
    f = open(filename)
    f2 = open("tag_outputs/usg_examples_llama.txt", "w")
    data = json.load(f)
    results = {}
    for i, sample in enumerate(data):
        labels = list(sample.keys())[2:-5]
        results[i] = {}
        results[i]["Input text"] = sample["tresc"]
        for label in labels:
            if type(sample[label]) is list:
                for item in sample[label]:
                    # print(item)
                    # print("\n")
                    if item["labels"][0] not in results[i].keys():
                        results[i][item["labels"][0]] = ""
                    results[i][item["labels"][0]] += item["text"] + "\n"

                # print(results[i])
                # print("\n")

    # print(results)
    final_example = ""
    for example_id in results.keys():
        for label in results[example_id].keys():
            # print(results[example_id])
            # print("\n")
            if label == "Input text":
                final_example += "Tekst wejściowy:\n" + results[example_id]["Input text"] + "\n"
                final_example += "Wyniki adnotacji:\n"
            else:
                final_example += label + ":\n" + results[example_id][label]

        final_example += "\n"

    f2.write(final_example)
    f.close()
    f2.close()


def tag_example():
    tags_pd = pd.read_csv("tag_outputs/usg_test.csv", delimiter=";", header=0, names=["Label", "Text"])
    tag_example = ""
    for label in tags_pd["Label"].unique():
        examples = tags_pd.loc[tags_pd['Label'] == label]
        text = " ".join(examples["Text"])
        tag_example += label + ":\n" + text + "\n"

    f = open("tag_outputs/usg_example_prompt.txt", "w")
    f.write(tag_example)
    f.close()


def retrieve_tags(input_filename, output_filename, tag_filename, test_len):
    os.makedirs("data/labels2", exist_ok=True)
    train_df = pd.read_csv(input_filename, delimiter=";", header=0,
                           names=["Text", "Output"])

    labels = pd.read_csv(tag_filename, delimiter=";", header=0)["Label"].drop_duplicates().tolist()
    results = {"Doc_Id": [], "label": [], "text": []}

    for i in train_df.index[test_len:]:
        # print(i)
        # if i == 562:
        #     break
        start_idx = 0
        potential_tags = re.findall(".+:", train_df["Output"][i])
        # print(potential_tags)
        
        tags = []
        for j in range(len(potential_tags)):
            if potential_tags[j][:-1] in labels:
                tags.append(potential_tags[j])

        full_text = train_df["Output"][i].strip()
        # print("Len of full text:", len(train_df["Output"][i]))
        # print("Input original text:\n", full_text)

        for j in range(len(tags)):
            if tags[j] == "Wyniki adnotacji:":
                start_idx = len(tags[j])
                # full_text = full_text[len(tags[j]):]
                continue
            idx1 = full_text.find(tags[j], start_idx)
            # print("Position of the tag in the text (idx1)", idx1)
            if j < len(tags) - 1:
                start_idx = idx1 + len(tags[j])
                idx2 = full_text.find(tags[j + 1], start_idx)
                # idx2 = full_text[idx1 + len(tags[j]):].find(tags[j + 1], start_idx)
                # print("Position of the next tag in the text (idx2)", idx2)
                text = full_text[idx1 + len(tags[j]):idx2].strip()
                start_idx = idx2
                # full_text = full_text[idx2:]
            else:
                text = full_text[idx1 + len(tags[j]):].strip()

            # print("Text after moving to the next tag:\n", full_text[start_idx:])

            # print("\n############## Results ##################")
            # print(tags[j])
            # print(text)

            # results["Input Text"].append(train_df["Text"][i])
            results["Doc_Id"].append(i)
            results["label"].append(tags[j])
            results["text"].append(text)

    # # print(results["Labels"][102])
    # # print(results["Text"][102])

    results_pd = pd.DataFrame(results)

    print(results_pd["label"].value_counts())

    results_pd.to_csv(output_filename, sep=";", columns=list(results.keys()), index=False)


def prepare_onco_data(input_filename, output_filename, tag_filename):
    os.makedirs("test_outputs")
    train_df = pd.read_csv(input_filename, delimiter=";", header=0)

    labels = pd.read_csv(tag_filename, delimiter=";", header=0)["Label"].drop_duplicates().tolist()
    print(f"Labels: {labels}")
    results = {"label": [], "text": []}

    for i in train_df.index:
        start_idx = 0
        potential_tags = re.findall("[A-Z].+:", train_df["TREŚĆ_OPIS_BADANIA"][i])
        
        tags = []
        for j in range(len(potential_tags)):
            if potential_tags[j][:-1] in labels:
                # print(f"Potential tag: {potential_tags[j]}")
                # to remove ':' at the end of a tag 
                tags.append(potential_tags[j])
                # tags.append(potential_tags[j].replace(":", ""))
        
        # input_text = train_df["Text"][i]

        full_text = train_df["TREŚĆ_OPIS_BADANIA"][i].strip()

        for j in range(len(tags)):
            if tags[j] == "Wyniki adnotacji:":
                start_idx = len(tags[j])
                continue
            idx1 = full_text.find(tags[j], start_idx)
            if j < len(tags) - 1:
                start_idx = idx1 + len(tags[j])
                idx2 = full_text.find(tags[j + 1], start_idx)
                text = full_text[idx1 + len(tags[j]):idx2].strip()
                start_idx = idx2
            else:
                text = full_text[idx1 + len(tags[j]):].strip()

            results["text"].append(text)
            results["label"].append(tags[j])

    results_pd = pd.DataFrame(results)

    results_pd.to_csv(output_filename, sep=";", columns=list(results.keys()), index=False)

    ret_labels = results_pd["label"].drop_duplicates().tolist()
    no_texts = len(results_pd["text"].drop_duplicates().tolist())

    print(f"Number of all labels: {len(results_pd)}")

    label_stat = {}
    for label in ret_labels:
        label_cnt = results_pd["label"].value_counts()[label]
        label_stat[label] = label_cnt

    print(label_stat)


def prepare_for_validation(input_filename, output_filename, tag_filename, test_len):
    os.makedirs("new_pretags_results", exist_ok=True)
    train_df = pd.read_csv(input_filename, delimiter=";", header=0)

    labels = pd.read_csv(tag_filename, delimiter=";", header=0)["Label"].drop_duplicates().tolist()
    print(f"Labels: {labels}")
    results = {"Doc_Id": [], "Input Text": [], "Labels": [], "Annotated Text": []}

    for i in train_df.index[test_len:]:
        start_idx = 0
        potential_tags = re.findall("[A-Z].+:", train_df["Output"][i])
        
        tags = []
        for j in range(len(potential_tags)):
            if potential_tags[j][:-1] in labels:
                # print(f"Potential tag: {potential_tags[j]}")
                tags.append(potential_tags[j])
        input_text = train_df["Text"][i]

        full_text = train_df["Output"][i].strip()

        for j in range(len(tags)):
            if tags[j] == "Wyniki adnotacji:":
                start_idx = len(tags[j])
                continue
            idx1 = full_text.find(tags[j], start_idx)
            if j < len(tags) - 1:
                start_idx = idx1 + len(tags[j])
                idx2 = full_text.find(tags[j + 1], start_idx)
                text = full_text[idx1 + len(tags[j]):idx2].strip()
                start_idx = idx2
            else:
                text = full_text[idx1 + len(tags[j]):].strip()

            results["Doc_Id"].append(i)
            results["Input Text"].append(input_text)
            results["Labels"].append(tags[j])
            results["Annotated Text"].append(text)

    results_pd = pd.DataFrame(results)

    results_pd.to_csv(output_filename, sep=";", columns=list(results.keys()), index=False)

    # ret_labels = results_pd["Labels"].drop_duplicates().tolist()
    # no_texts = len(results_pd["Input Text"].drop_duplicates().tolist())

    # print(f"Number of input texts: {no_texts}")

    # label_stat = {}
    # for label in ret_labels:
    #     label_cnt = results_pd["Labels"].value_counts()[label]
    #     label_stat[label] = label_cnt

    # print(label_stat)


def split_onco_data(input_filename, train_filename):#, test_filename, split=0.2):
    input_df = pd.read_csv(input_filename, delimiter=";", header=0)

    labels = input_df["label"].drop_duplicates().tolist()

    train_df = pd.DataFrame()
    # test_df = pd.DataFrame()

    for label in labels:
        # label_df = input_df[input_df["label"] == label]
        # test_label_df = label_df.sample(frac=split)
        # train_label_df = label_df.drop(test_label_df.index)
        train_label_df = input_df[input_df["label"] == label]
        train_df = pd.concat([train_df, train_label_df], axis=0)
        # test_df = pd.concat([test_df, test_label_df], axis=0)

    print(f"Train data split:\n", train_df["label"].value_counts())
    train_df.to_csv(train_filename, sep=";", columns=list(train_df.keys()), index=False)
    # test_df.to_csv(test_filename, sep=";", columns=list(test_df.keys()), index=False)


# def labels_to_dig(train_filename, test_filename, tag_filename):
def labels_to_dig(train_filename, tag_filename):
    train_df = pd.read_csv(train_filename, delimiter=";", header=0)
    # test_df = pd.read_csv(test_filename, delimiter=";", header=0)
    labels_df = pd.read_csv(tag_filename, delimiter=";", header=0)
    # We must convert labels names into numbers !!!

    labels = labels_df["Label"].unique()

    print(labels)

    no_labels = len(labels)
    labels_no = [i for i in range(no_labels)]
    
    labels_to_dig = dict(zip(labels, labels_no))

    print(labels_to_dig)
    
    labels_digs = []
    for idx in train_df.index:
        label_dig = labels_to_dig[train_df["label"][idx].replace(":", "")]
        labels_digs.append(label_dig)

    train_df["label_digit"] = labels_digs
    train_df = train_df.rename(columns={"Annotated text": "text", "label": "label_name", "label_digit": "label"})

    # labels_digs = []
    # for idx in test_df.index:
    #     label_dig = labels_to_dig[test_df["label"][idx].replace(":", "")]
    #     # label_dig = test_df["label"][idx]
    #     labels_digs.append(label_dig)

    # test_df["label_digit"] = labels_digs
    # test_df = test_df.rename(columns={"label": "label_name", "label_digit": "label"})

    train_df.to_csv(train_filename, sep=";", columns=list(train_df.keys()), index=False)
    # test_df.to_csv(test_filename, sep=";", columns=list(test_df.keys()), index=False)


def clear_tags(medical_type):
    train_df = pd.read_csv(f"data/labels/{medical_type}_train_data.csv", delimiter=";", header=0)
    test_df = pd.read_csv(f"data/labels/{medical_type}_test_data.csv", delimiter=";", header=0)

    train_df["label_name"] = train_df["label_name"].apply(lambda x : x.replace(":", ""))
    test_df["label_name"] = test_df["label_name"].apply(lambda x : x.replace(":", ""))

    train_df.to_csv(f"data/labels/{medical_type}_train_data.csv", sep=";", columns=list(train_df.keys()), index=False)
    test_df.to_csv(f"data/labels/{medical_type}_test_data.csv", sep=";", columns=list(test_df.keys()), index=False)


def check_data(medical_type):
    train_df = pd.read_csv(f"data/labels/{medical_type}_train_data.csv", delimiter=";", header=0)
    # test_df = pd.read_csv(f"data/labels/{medical_type}_test_data.csv", delimiter=";", header=0)

    train_labels = train_df["label"].unique()
    train_labels2 = train_df["label"].drop_duplicates().tolist()

    # print(train_labels)
    print(train_labels2)


def correct_train_data(corrected_train_data_filename, test_data_filename, output_filename):
    corrected_train_df = pd.read_csv(corrected_train_data_filename, delimiter=";", header=0)
    test_df = pd.read_csv(test_data_filename, delimiter=";", header=0)

    new_train_data = {"text": corrected_train_df["text"].to_list(), "label_name": corrected_train_df["pred_label"].to_list(), "label": []}

    labels_id_df = test_df["label"].drop_duplicates()
    labels_df = test_df["label_name"][labels_id_df.index]

    labels2id = {}

    print(labels_id_df)
    print(labels_df)
    for idx in labels_id_df.index:
        label_name = labels_df[idx]
        label_id = labels_id_df[idx]
        labels2id[label_name] = label_id

    print(labels2id)
    for idx in corrected_train_df.index:
        label_name = corrected_train_df["pred_label"][idx]
        new_train_data["label"].append(labels2id[label_name])

    
    new_train_data_df = pd.DataFrame(new_train_data)
    new_train_data_df.to_csv(output_filename, sep=";", columns=list(new_train_data_df.keys()), index=False)


def reduce_duplicates(train_data_filename):
    # data/labels/wywiad_only_llm_train_data.csv number of examples:
    # before dedup: 2167
    # after dedup: 1492

    # data/labels/wywiad_bielik_train_data.csv number of examples:
    # before dedup: 4854
    # after dedup: 3199

    # data/labels/usg_train_data.csv number of examples:
    # before dedup: 15718
    # after dedup: 7168

    train_df = pd.read_csv(train_data_filename, delimiter=";", header=0)

    old_len = len(train_df.index)

    dedup_text_df = train_df["text"].drop_duplicates()

    print(f"{train_data_filename} number of examples:\nbefore dedup: {old_len}\nafter dedup: {len(dedup_text_df.index)}")

    dedup_train_df = train_df.iloc[dedup_text_df.index]
    dedup_train_df.to_csv(train_data_filename, sep=";", columns=list( dedup_train_df.keys()), index=False)


def analyze_datasets(train_data_filename):
    train_df = pd.read_csv(train_data_filename, delimiter=";", header=0)

    dataset_name = train_data_filename.split("/")[-1].split(".")[0]
    labels_count = train_df["label_name"].value_counts()

    print(dataset_name)
    print(labels_count)


def prepare_for_validation2(input_filename, gt_filename, output_filename, tag_filename, end_idx):
    train_df = pd.read_csv(input_filename, delimiter=";", header=0)
    gt_df = pd.read_csv(gt_filename, delimiter=";", header=0)

    labels = pd.read_csv(tag_filename, delimiter=";", header=0)["Label"].drop_duplicates().tolist()
    print(f"Labels: {labels}")
    results = {"Full text": [], "label": [], "Annotated Text": []}

    gt_texts = gt_df["Full text"].drop_duplicates().to_list()

    for i in train_df.index:
        if train_df["Text"][i] not in gt_texts:
            continue

        if i == end_idx:
            break
        
        start_idx = 0
        potential_tags = re.findall("[A-Z].+:", train_df["Output"][i])
        
        tags = []
        for j in range(len(potential_tags)):
            if potential_tags[j][:-1] in labels:
                # print(f"Potential tag: {potential_tags[j]}")
                tags.append(potential_tags[j])
        
        input_text = train_df["Text"][i]

        full_text = train_df["Output"][i].strip()

        print(f"Finding tags for sample {i} tags are:\n{tags}")
        for j in range(len(tags)):
            if tags[j] == "Wyniki adnotacji:":
                start_idx = len(tags[j])
                continue
            idx1 = full_text.find(tags[j], start_idx)
            if j < len(tags) - 1:
                start_idx = idx1 + len(tags[j])
                idx2 = full_text.find(tags[j + 1], start_idx)
                text = full_text[idx1 + len(tags[j]):idx2].strip()
                start_idx = idx2
            else:
                text = full_text[idx1 + len(tags[j]):].strip()

            results["Full text"].append(input_text)
            results["label"].append(tags[j].replace(":", ""))
            results["Annotated Text"].append(text)
        
        if len(tags) == 0:
            results["Full text"].append(input_text)
            results["label"].append("")
            results["Annotated Text"].append("")

    results_pd = pd.DataFrame(results)

    results_pd.to_csv(output_filename, sep=";", columns=list(results.keys()), index=False)


def retrieve_tags_from_labelstudio2(input_filename, output_filename, end_idx):
    # No of columns 3n + 9, where n - number of tags
    clinical_category = input_filename.split("/")[-1].split("_")[0]
    input_df = pd.read_csv(input_filename, delimiter=",", header=0)
    no_tags = (len(input_df.columns) - 9) // 3
    results_dict = {"Full text": [], "Annotated Text": [], "label": []}

    if clinical_category == 'wywiad':
        annotation_columns, tag_ver_columns, tag_columns = input_df.columns[1:1+no_tags], input_df.columns[6+no_tags:6+2*no_tags], input_df.columns[-(1+no_tags):-1]
    else: # echo, patomorfology
        annotation_columns, tag_ver_columns, tag_columns = input_df.columns[-(1+no_tags):-1], input_df.columns[-(3+2*no_tags):-(3+no_tags)], input_df.columns[5:5+no_tags]

    for idx in input_df.index:
        if idx == end_idx:
            break

        for annotation_no, tag_ver, tag_no in zip(annotation_columns, tag_ver_columns, tag_columns):
        #     print(f"{annotation_no}, {tag_ver}, {tag_no}")
        # break
            if pd.isna(input_df[tag_no][idx]):
                # We detect an end of tags for this example
                if clinical_category == 'wywiad':
                    break
                else:
                    continue
            
            if input_df[tag_ver][idx] != "Poprawne":
                continue
            
            print(idx)
            results_dict["Full text"].append(input_df['base_text'][idx])
            results_dict["Annotated Text"].append(input_df[annotation_no][idx])
            results_dict["label"].append(input_df[tag_no][idx])

        # if idx > 30:
        #     break

    # print(results_dict["text"])
    # print(results_dict["label"])
    results_df = pd.DataFrame(results_dict)
    # print(results_df["label"])
    results_df.to_csv(output_filename, sep=";", columns=list(results_df.keys()), index=False)


def prepare_onco_data2(input_filename, tag_filename):
    os.makedirs("data/teksty", exist_ok=True)
    os.makedirs("tag_outputs", exist_ok=True)
    train_df = pd.read_csv(input_filename, delimiter=";", header=0)
    print("Number of samples before dedup: ", len(train_df.index))
   
    dedup_train_df = train_df['TREŚĆ_OPIS_BADANIA'].drop_duplicates()
    train_df = train_df.iloc[dedup_train_df.index]
    print("Number of samples after dedup: ", len(train_df.index))

    labels = pd.read_csv(tag_filename, delimiter=";", header=0)["Label"].drop_duplicates().tolist()
    # print(f"Labels: {labels}")
    results = {"Full text": [], "Annotated text": [], "label": []}
    no_icl_examples = 3
    icl_examples = ""

    for i in train_df.index:
        start_idx = 0
        potential_tags = re.findall("[A-Z].+:", train_df["TREŚĆ_OPIS_BADANIA"][i])
        
        tags = []
        for j in range(len(potential_tags)):
            if potential_tags[j][:-1] in labels:
                # print(f"Potential tag: {potential_tags[j]}")
                # to remove ':' at the end of a tag 
                tags.append(potential_tags[j])
                # tags.append(potential_tags[j].replace(":", ""))
        
        # input_text = train_df["Text"][i]
        input_full_text = ""
        full_text = train_df["TREŚĆ_OPIS_BADANIA"][i].strip()
        icl_labels = ""
        for j in range(len(tags)):
            if tags[j] == "Wyniki adnotacji:":
                start_idx = len(tags[j])
                continue
            idx1 = full_text.find(tags[j], start_idx)
            if j < len(tags) - 1:
                start_idx = idx1 + len(tags[j])
                idx2 = full_text.find(tags[j + 1], start_idx)
                text = full_text[idx1 + len(tags[j]):idx2].strip()
                start_idx = idx2
            else:
                text = full_text[idx1 + len(tags[j]):].strip()

            input_full_text += text + " "

            icl_labels += "\n" + tags[j] + "\n" + text + "\n"
            if i >= no_icl_examples:
                results["Annotated text"].append(text)
                results["label"].append(tags[j].replace(":", ""))

        if i < no_icl_examples:
            icl_examples += "Tekst wejściowy:\n" + input_full_text + "\n"
            icl_examples += "\nWyniki adnotacji:\n"
            icl_examples += icl_labels + "\n"
        else:
            for _ in range(len(tags)):
                results["Full text"].append(input_full_text)

    f_icl_examples = open("tag_outputs/onkologia_examples_llama.txt", "w")
    f_icl_examples.write(icl_examples)
    f_icl_examples.close()

    results_pd = pd.DataFrame(results)
    results_pd.to_csv("data/teksty/onkologia.csv", sep=";", columns=list(results.keys()), index=False)


# analyze_datasets("data/labels/wywiad_train_data.csv")
# correct_train_data("tag_results/new_tags_knn_3_neighbors_embeedings_wywiad_bielik.csv", "data/labels/wywiad_test_data.csv", "data/labels/wywiad_bielik_knn3_train_data.csv")
# reduce_duplicates("data/labels/wywiad_only_llm_train_data.csv")

# retrieve_incontext_example_tags("annotations/usg_poprawione.json")
# retrieve_mass("annotations/usg_test_labels.json", "data/labels/usg_test_data.csv")
# prepare_for_tagging("data/specjalizacje/Echo/echo_examples.csv", "tag_outputs/echo_examples_llama.txt", "tag_outputs/echo_test.csv")

# retrieve_tags("test_outputs/usg_llama3.1-70B.csv", "data/labels/usg_train_data.csv", "tag_outputs/usg_test.csv", 498)
# prepare_onco_data(input_filename="data/specjalizacje/Onkologia/onkologia_pet.csv", tag_filename="data/specjalizacje/Onkologia/onkologia_test.csv")

# split_onco_data(input_filename="test_outputs/onkologia_pet_tags.csv", train_filename="data/labels/onkologia_train_data.csv", test_filename="data/labels/onkologia_test_data.csv")


# split_onco_data(input_filename="data/teksty/onkologia.csv", train_filename="data/labels/onkologia_train_data.csv")
# labels_to_dig("data/labels/onkologia_train_data.csv", "tag_outputs/onkologia_test.csv")

retrieve_tags("llm_pretags_outputs/usg_Llama3.1-70B.csv", "data/labels2/usg_train_data.csv", "tag_outputs/usg_test.csv", 498)
retrieve_tags("llm_pretags_outputs/wywiad_Llama3.1-70B.csv", "data/labels2/wywiad_train_data.csv", "tag_outputs/wywiad_test.csv", 561)
retrieve_tags("llm_pretags_outputs/patomorfologia_Llama3.1-70B.csv", "data/labels2/patomorfologia_train_data.csv", "tag_outputs/patomorfologia_test.csv", 0)
retrieve_tags("llm_pretags_outputs/echo_Llama3.1-70B.csv", "data/labels2/echo_train_data.csv", "tag_outputs/echo_test.csv", 0)
# prepare_onco_data2(input_filename="data/specjalizacje/Onkologia/onkologia_pet.csv", tag_filename="data/specjalizacje/Onkologia/onkologia_test.csv")
# split_onco_data(input_filename="data/teksty/onkologia.csv", train_filename="data/labels/onkologia_train_data.csv")

# prepare_for_validation("llm_pretags_outputs/echo_Llama3.1-70B.csv", "new_pretags_results/echo_tags.csv", "tag_outputs/echo_test.csv", 0)
# prepare_for_validation("llm_pretags_outputs/onkologia_Llama3.1-70B.csv", "new_pretags_results/onkologia_tags.csv", "tag_outputs/onkologia_test.csv", 0)
# prepare_for_validation("llm_pretags_outputs/wywiad_Llama3.1-70B.csv", "new_pretags_results/wywiad_tags.csv", "tag_outputs/wywiad_test.csv", 0)
# prepare_for_validation("llm_pretags_outputs/patomorfologia_Llama3.1-70B.csv", "new_pretags_results/patomorfologia_tags.csv", "tag_outputs/patomorfologia_test.csv", 0)
# prepare_for_validation("llm_pretags_outputs/usg_Llama3.1-70B.csv", "new_pretags_results/usg_tags.csv", "tag_outputs/usg_test.csv", 0)
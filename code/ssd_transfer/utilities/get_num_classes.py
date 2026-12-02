import os
from json import load
from pathlib import Path

from bs4 import BeautifulSoup


if __name__ == "__main__":

    parameter_filename = "parameters.json"

    current_dir = Path(__file__).parent
    with open(current_dir / parameter_filename, 'r') as f:
        params = load(f)
    root_path = params.get("dataset_path")      # Set your path to data in the joined json


    xml_files_list = []

    for file in os.listdir(root_path):
        if file.endswith(".xml"):
            xml_files_list.append(os.path.join(root_path, file))

    print(f"{len(xml_files_list)} xml files")

    classes_set = set()
    global_list = []

    for xml_filepath in xml_files_list:
        with open(os.path.join(xml_filepath)) as f:
            soup = BeautifulSoup(f, 'xml')

        folder = soup.folder.text

        # Get a list of all objects in this image.
        objects = soup.find_all('object')

        for obj in objects:
            class_name = obj.find('name', recursive=False).text
            classes_set.add(class_name)
            global_list.append(class_name)

    print(classes_set)
    number = {}
    for class_name in classes_set:
        number[class_name] = global_list.count(class_name)
    print(number)

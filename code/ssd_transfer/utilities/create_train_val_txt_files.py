import os
from json import load
from pathlib import Path

from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split


if __name__ == "__main__":

    parameter_filename = "parameters.json"

    current_dir = Path(__file__).parent
    with open(current_dir / parameter_filename, 'r') as f:
        params = load(f)
    root_path = Path(params["dataset_path"])    # Set your path to data in the joined json
    valid_size = params["valid_pct"]/100        # Set proportion of val data in the joined json


    # list all jpg and xml files
    images_temp_list = []
    xml_files_temp_list = []

    for file in os.listdir(root_path):
        if file.endswith(".jpg"):
            images_temp_list.append(os.path.join(root_path, file))
        elif file.endswith(".xml"):
            xml_files_temp_list.append(os.path.join(root_path, file))

    print(f"{len(images_temp_list)} candidate image files")
    print(f"{len(xml_files_temp_list)} candidate xml files")

    images_list = []
    xml_files_list = []
    labels_list = []


    # take only jpeg files with corresponding xml file
    # and take only classes of your choice: choose your own!
    class_filter = params["class_filter"]       # Set classes you want to select in the joined json
    min_size_filter = params["min_size_filter"] # Set minimum size filter in the joined json
    for xml_file_path in xml_files_temp_list:
        xml_path_chopped = xml_file_path.split('.')[0]
        with open(os.path.join(xml_file_path)) as f:
            soup = BeautifulSoup(f, 'xml')

        folder = soup.folder.text
        w = int(soup.find('width').text)
        h = int(soup.find('height').text)

        if w < min_size_filter or h < min_size_filter:
            continue


        # Get a list of all objects in this image
        objects = soup.find_all('object')

        for obj in objects:
            class_name = obj.find('name', recursive=False).text
            if class_name in class_filter:
                if xml_path_chopped + '.jpg' in images_temp_list:
                    images_list.append(xml_path_chopped + '.jpg')
                    xml_files_list.append(xml_file_path)
                    labels_list.append(class_name)

    print(f"{len(images_list)} selected image files")
    print(f"{len(xml_files_list)} selected xml files")


    # randomly take a percentage as training set
    train_images_list, val_images_list, labels_train, labels_val = train_test_split(images_list, labels_list, test_size=valid_size, random_state=42, shuffle=True)

    print(f"{len(train_images_list)} images for training")
    print(f"{len(val_images_list)} images for validation")
    print(f"{len(train_images_list) + len(val_images_list)} total images")


    # write the names in one file per set
    with open(os.path.join(root_path.parent, "image_names_train.txt"), "w+") as file_writer:
        for image_path in train_images_list:
            image_name_chopped = image_path.split('.')[0].split("\\")[-1]
            file_writer.write("%s\n" % image_name_chopped)

    with open(os.path.join(root_path.parent, "image_names_val.txt"), "w+") as file_writer:
        for image_path in val_images_list:
            image_name_chopped = image_path.split('.')[0].split("\\")[-1]
            file_writer.write("%s\n" % image_name_chopped)

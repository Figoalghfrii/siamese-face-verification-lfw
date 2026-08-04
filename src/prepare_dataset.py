import os
import random
import pickle

from sklearn.model_selection import train_test_split

# Konfigurasi direktori dan parameter rasio data

DATA_DIR = "data"
OUTPUT_DIR = "pairs"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_STATE = 42

random.seed(RANDOM_STATE)

# Scan dataset dan simpan folder yang memiliki minimal 5 gambar

people = {}

for person in os.listdir(DATA_DIR):

    person_path = os.path.join(DATA_DIR, person)

    if not os.path.isdir(person_path):
        continue

    image_files = []

    for image_name in os.listdir(person_path):

        image_path = os.path.join(person_path, image_name)

        if image_name.lower().endswith(
                (".jpg", ".jpeg", ".png")):
            image_files.append(image_path)

    # Hanya gunakan folder yang memiliki
    # minimal lima gambar

    if len(image_files) >= 5:
        people[person] = image_files

print(f"Jumlah orang: {len(people)}")

# Pembagian train/val/test secara person-level untuk mencegah kebocoran data

person_names = list(people.keys())

train_people, temp_people = train_test_split(
    person_names,
    test_size=(1 - TRAIN_RATIO),
    random_state=RANDOM_STATE,
    shuffle=True
)

val_people, test_people = train_test_split(
    temp_people,
    test_size=0.50,
    random_state=RANDOM_STATE,
    shuffle=True
)

print("\n========== PERSON SPLIT ==========")
print(f"Train people : {len(train_people)}")
print(f"Val people   : {len(val_people)}")
print(f"Test people  : {len(test_people)}")

# Fungsi utama pembuat pasangan data wajah


def create_pairs(person_list):

    subset = {
        person: people[person]
        for person in person_list
    }

    positive_pairs = []

    # Pasangan positif (orang yang sama)

    for person, images in subset.items():

        count = 0
        for i in range(len(images)):
            for j in range(i + 1, len(images)):

                if count >= 15:  # Batasi maksimal 15 pasangan positif per orang
                    break

                positive_pairs.append(
                    (images[i], images[j], 1)
                )
                count += 1

    # Pasangan negatif (orang yang berbeda)

    negative_pairs = []

    names = list(subset.keys())

    for _ in range(len(positive_pairs)):

        person_a, person_b = random.sample(names, 2)

        image_a = random.choice(subset[person_a])
        image_b = random.choice(subset[person_b])

        negative_pairs.append(
            (image_a, image_b, 0)
        )

    pairs = positive_pairs + negative_pairs

    random.shuffle(pairs)

    return pairs


# Inisialisasi pembuatan pasangan data train, val, dan test

train_pairs = create_pairs(train_people)
val_pairs = create_pairs(val_people)
test_pairs = create_pairs(test_people)

print("\n========== PAIR SPLIT ==========")
print(f"Train pairs : {len(train_pairs)}")
print(f"Val pairs   : {len(val_pairs)}")
print(f"Test pairs  : {len(test_pairs)}")

# Simpan data pasangan ke dalam file pickle

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.join(OUTPUT_DIR, "train_pairs.pkl"), "wb") as f:
    pickle.dump(train_pairs, f)

with open(os.path.join(OUTPUT_DIR, "val_pairs.pkl"), "wb") as f:
    pickle.dump(val_pairs, f)

with open(os.path.join(OUTPUT_DIR, "test_pairs.pkl"), "wb") as f:
    pickle.dump(test_pairs, f)

print("\nDataset berhasil disimpan.")
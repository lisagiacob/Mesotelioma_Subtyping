# Convert the orignal patients CSV into the required format for the dataset
import argparse
import csv
import os

"""
    Function to create slide ID from patient ID that matches the expeted format for the SWI file names
    corresponding to each patient.
    The orignale CSV contains the partient ID structired as 'MES TOR{mumber}', where {mumber} is a unique incremental number.
    while the slide file are named as 'M-{number}.ndpi'
"""
def create_slide_id(patient_id):
    numeric_id = patient_id[7:]  # Extract the numeric part after 'MES TOR'
    return f'M-{numeric_id}'

"""
    Function to clean the final CSV by removing rows that correspond to slide/patients that do not exist
    in the dataset folder containing the WSIs.
"""
def clean_csv(dataset_dir, output_csv):
    valid_rows = []
    
    with open(output_csv, 'r') as complete_csv:
        reader = csv.DictReader(complete_csv)
        for row in reader:
            slide_id = row['slide_id']
            wsi_path = os.path.join(dataset_dir, f'{slide_id}.ndpi')
            if os.path.exists(wsi_path):
                valid_rows.append(row)
            else:
                print(f'Warning: WSI file {wsi_path} does not exist. Skipping this entry.')
                
    with open(output_csv, 'w', newline='') as cleaned_csv:
        fieldnames = ['case_id', 'slide_id', 'label']
        writer = csv.DictWriter(cleaned_csv, fieldnames=fieldnames)
        writer.writeheader()
        for row in valid_rows:
            writer.writerow(row)
        
        print(f'Cleaned CSV saved to {output_csv} with {len(valid_rows)} valid entries.')

def main(args):
    input_csv = args.input_csv
    output_csv = args.output_csv
    label_column = args.label_column
    id_column = args.id_column

    with open(input_csv, 'r', encoding='utf-8-sig') as infile, open(output_csv, 'w', newline='') as outfile:
        reader = csv.DictReader(infile, delimiter=';')
        fieldnames = ['case_id', 'slide_id', 'label']
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)

        writer.writeheader()
        index = 0 
        for row in reader:
            patient_id = row[id_column]
            slide_id = create_slide_id(patient_id)
            label = row[label_column]
            if patient_id != '' and label != '':
                index += 1
                print(f'Processing patient {index}: case_id: {patient_id}, slide_id: {slide_id}, label: {label}')
                writer.writerow({'case_id': patient_id, 'slide_id': slide_id, 'label': label})

    print(f'Processed CSV saved to {output_csv}')
    
parser = argparse.ArgumentParser(description='Extract CSV Dataset')
parser.add_argument('--input_csv', type=str, required=False, help='Path to the input CSV file containing patient data')
parser.add_argument('--output_csv', type=str, required=True, help='Path to save the processed CSV file')
parser.add_argument('--label_column', type=str, default='label', help='Name of the column containing labels in the input file')
parser.add_argument('--id_column', type=str, default='patient_id', help='Name of the column containing patient IDs in the input file')
parser.add_argument('--clean', action='store_true', help='Flag to clean the CSV by removing non-existing WSIs')
parser.add_argument('--dataset_dir', type=str, required=False, help='Path to the dataset directory containing WSIs')

args = parser.parse_args()
if __name__ == '__main__':
    if args.clean and args.input_csv is not None:
        main(args)
        clean_csv(args.dataset_dir, args.output_csv)
    elif args.input_csv is not None:
        main(args)
    elif args.clean:
        clean_csv(args.dataset_dir, args.output_csv)
    
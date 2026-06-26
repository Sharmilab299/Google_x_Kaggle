import csv
import os

source_file = './Loan/train.csv'
output_dir = './Traindata'

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

print(f"Reading {source_file}...")

def write_chunk(filename, header, rows):
    path = os.path.join(output_dir, filename)
    print(f"Writing {len(rows)} rows to {filename}...")
    with open(path, 'w', newline='') as f_out:
        writer = csv.writer(f_out)
        writer.writerow(header)
        writer.writerows(rows)

chunk_size = 120000
current_chunk = []
current_file_index = 1
rows_processed = 0

with open(source_file, 'r', newline='') as f_in:
    reader = csv.reader(f_in)
    header = next(reader)
    
    for row in reader:
        current_chunk.append(row)
        rows_processed += 1
        
        if len(current_chunk) == chunk_size:
            write_chunk(f'train_part_{current_file_index}.csv', header, current_chunk)
            current_chunk = []
            current_file_index += 1

    # Write remaining
    if current_chunk:
        write_chunk(f'train_part_{current_file_index}.csv', header, current_chunk)

print(f"Done. Processed {rows_processed} rows into {current_file_index} files.")

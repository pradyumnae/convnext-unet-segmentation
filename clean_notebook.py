import json
import os
import sys

def clean_notebook(path):
    with open(path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    cleaned_cells = []
    seen_code = set()

    for cell in nb.get('cells', []):
        if cell['cell_type'] == 'code':
            # clear outputs and execution count
            cell['outputs'] = []
            cell['execution_count'] = None
            
            source = "".join(cell.get('source', []))
            
            # Skip if cell is empty or if we have seen the exact same code before
            if not source.strip():
                continue
                
            if source in seen_code:
                print("Skipping duplicate cell")
                continue
                
            seen_code.add(source)
            cleaned_cells.append(cell)
        else:
            cleaned_cells.append(cell)
            
    nb['cells'] = cleaned_cells
    
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    
    print(f"Cleaned {path} successfully!")

if __name__ == '__main__':
    clean_notebook(sys.argv[1])

import psycopg2
import pandas as pd

def get_connection():
    return psycopg2.connect(
        host="branchhomeworkdb.cv8nj4hg6yra.ap-south-1.rds.amazonaws.com",
        port=5432,
        user="datascientist",
        password="47eyYBLT0laW5j9U24Uuy8gLcrN",
        database="branchdsproject2025"
    )

def read_table(table_name, limit=None):
    conn = get_connection()
    
    if limit:
        query = f"SELECT * FROM {table_name} LIMIT {limit};"
    else:
        query = f"SELECT * FROM {table_name};"
        
    df = pd.read_sql(query, conn)
    conn.close()
    return df

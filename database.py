import sqlite3
import pandas as pd


# load csv
CSV_PATH = "data/piano_practice_log.csv"
DB_PATH = "piano_practice.db"

df = pd.read_csv(CSV_PATH)


# creating db
conn = sqlite3.connect(DB_PATH)

# store df as table
df.to_sql("practice_sessions", conn, if_exists="replace", index=False)

print("the database works lets goooooo")

# sql queries
cursor = conn.cursor()

print("\navg num of mistakes per piece:")
query1 = """
SELECT 
    "Title of Piece",
    AVG("Mistake count") AS avg_mistakes
FROM practice_sessions
GROUP BY "Title of Piece";
"""
for row in cursor.execute(query1):
    print(row)

print("\navg practice length per day:")
query2 = """
SELECT 
    Date,
    AVG("Length of Practice (Minutes)") AS avg_minutes
FROM practice_sessions
GROUP BY Date;
"""
for row in cursor.execute(query2):
    print(row)

print("\nhardest practice days (difficulty >= 8):")
query3 = """
SELECT 
    Date,
    "Title of Piece",
    "Difficulty that day (1-10)",
    "Mistake count"
FROM practice_sessions
WHERE "Difficulty that day (1-10)" >= 8;
"""
for row in cursor.execute(query3):
    print(row)

conn.close()

print("\ndb queries are working")

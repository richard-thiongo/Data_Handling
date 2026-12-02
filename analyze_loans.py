from pathlib import Path

import numpy as np


csvPath = Path(__file__).with_name("Loan_prediction_dataset.csv")

with open(csvPath, encoding="utf-8") as csvFile:
    headers = csvFile.readline().strip().split(",")
    loanAmountColumn = headers.index("LoanAmount")
    loanAmounts = np.genfromtxt(
        csvFile,
        delimiter=",",
        usecols=loanAmountColumn,
        dtype=float,
        missing_values="",
        filling_values=np.nan,
    )

loanAmounts = np.atleast_1d(loanAmounts)
loanAmounts = loanAmounts[np.isfinite(loanAmounts)]

if loanAmounts.size == 0:
    raise ValueError("The CSV file contains no valid loan amounts.")

print(f"Valid loan amounts: {loanAmounts.size}")
# Calculate the average loan amount.
print(f"Mean: {np.mean(loanAmounts):.2f}")
# Find the middle loan amount when the values are sorted.
print(f"Median: {np.median(loanAmounts):.2f}")
# Measure how spread out the loan amounts are.
print(f"Standard deviation: {np.std(loanAmounts):.2f}")

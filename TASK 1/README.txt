Aim
To prepare the customer data for churn prediction. I check missing values, change the contract column into numbers without leakage, and plan the train and test split.

Data used
I used practice-data.csv. It is fictional practice data with 160 rows and 6 columns: customer_id, tenure_months, monthly_charge, tickets, contract and churn.

Tools and setup
Python 3 with pandas and scikit-learn. To run it, use: python prepare_customer_history.py in the same folder.

Assumptions
tenure_months is in months. tenure_months, monthly_charge and tickets must be 0 or more. churn must be 0 or 1. contract must be Monthly, Quarterly or Annual. The data is synthetic (fictional).

Step 1: Checking missing values
I checked all 6 columns for missing values and found 0. I did not fill or change any value. The original file was not changed.

Step 2: Encoding contract
I changed contract into two 0/1 columns, contract_Quarterly and contract_Annual. Monthly is when both are 0. I used a fixed rule and did not use the churn column, so there is no leakage.

Step 3: Split plan
I split the data 80% train (128 rows) and 20% test (32 rows). Both parts keep about 20% churn. The split was done before encoding, so the test data does not affect training.

Validation tests
Test 1, normal data: the split worked and no problems were found. Passed.
Test 2, missing value: one blank value was reported and the run stopped. Nothing was filled. Passed.
Test 3, wrong value: tickets = -3 was flagged and the run stopped. Passed.
The details are in validation-results.csv.

Files
Input: practice-data.csv
Output: clean-table.csv, train.csv, test.csv
Tests: validation-results.csv and the test_inputs folder
Code: prepare_customer_history.py

Limitations
The data has only 8 unique customer_id values, so I treated each row as a separate record. The test set is small (32 rows), so results from it can change a lot. The data is fictional, so the results do not apply to real customers.

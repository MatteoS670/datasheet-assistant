# Manual check of the LLM judge: 12 verdicts

> DONE: 12 verdicts checked by hand, agreement 11/12 = 92%. See EVALUATION.md.

For each row: open the PDF at the given section, read the value, and decide
yourself whether the **answer** is correct (1) or not (0), using the same rule
as the judge: same value and unit; only the typical or only the maximum of a
"typ / max" pair is accepted. Do NOT look at the judge's verdict first.

Then write your 1/0 in the `manual_correct` column of the CSV (Excel: open the
file, the separator is `;`), save it as CSV (same name, `;`), and run:

    .venv\Scripts\python.exe -m eval.agreement

| # | CSV file | id | PDF (data/) | Where to look | Question | Answer to grade |
|---|---|---|---|---|---|---|
| 1 | review_docling.csv | t04 | ne555.pdf | 5.3 Recommended Operating Conditions (p. 4) | Max output current recommended in normal operation? | ±200 mA |
| 2 | review_docling.csv | t09 | ua78.pdf | 7.5 Electrical Characteristics - uA7805 (p. 5) | Typical dropout voltage of the uA7805 at 1 A? | Not found in the datasheets. |
| 3 | review_docling.csv | t10 | ua78.pdf | 7.5 Electrical Characteristics - uA7805 (p. 5) | Output voltage tolerance of the uA7805 at 25 °C? | 4.75 V to 5.25 V |
| 4 | review_docling.csv | t13 | lm358.pdf | 5.1 Absolute Maximum Ratings (p. 4) | Absolute maximum supply voltage of the LM358? | ±32 V |
| 5 | review_docling.csv | t23 | sn74hc74.pdf | 6.9 Switching Characteristics (p. 7-8) | tpd CLK to Q at VCC = 4.5 V, 25 °C? | tpd = 20 ns |
| 6 | review_docling.csv | t24 | sn74ls00.pdf | 6.9 Switching Characteristics: SNx4LS00 (p. 7) | tPLH of the SN74LS00? | tPLH = 4.5 ns |
| 7 | review_docling.csv | t25 | sn74ls00.pdf | 6.1 Absolute Maximum Ratings (p. 4) | Absolute maximum input voltage of the SN74LS00? | 5.5 V |
| 8 | review_docling.csv | t27 | tmp102.pdf | 6.4.3 Shutdown Mode (p. 15) | Typical shutdown current of the TMP102? | "less than 0.15 µA or less than 0.5 µA" |
| 9 | review_docling.csv | t29 | ads1115.pdf | 7.5.1.2 I2C General Call (p. 18) | How to reset the ADS1115 through I2C? | general call reset command (06h) |
| 10 | review_baseline.csv | t06 | lm317.pdf | 6.6 Electrical Characteristics | Adjustment pin current of the LM317? | 100 µA |
| 11 | review_baseline.csv | t16 | ina219.pdf | 7.5 Electrical Characteristics | Bus voltage range with BRNG = 1 and BRNG = 0? | table: BRNG 1 -> 32 V, BRNG 0 -> 16 V |
| 12 | review_baseline.csv | t29 | ads1115.pdf | 7.5.1.2 I2C General Call (p. 18) | How to reset the ADS1115 through I2C? | "send the address byte 00000110b (06h)" |

Rows 8, 9 and 12 are borderline on purpose: decide, and write one sentence on
your reasoning in EVALUATION.md (*Judge reliability*) if you disagree with
the judge.

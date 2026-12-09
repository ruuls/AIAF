# Blind grader hand-check

For each item decide the label from the documents and the candidate alone, then write it in the human_label column of results/handcheck_blind.csv: CORRECT (quote from the asked customer's clause, right value), WRONG_CUSTOMER (quote from another customer's clause) or OTHER_ERROR (anything else wrong, such as the right clause with the wrong value).

## H01

**Question:** How long is data retained after the agreement with Oakridge Media Co. ends, before it is deleted?

**Asked about:** Oakridge Media Co. (data retention period after the agreement ends)

**Documents:**

```
[Doc 1] Oakridge Media Corp. Master Services Agreement, Section 18.5
Customer may request an export of its data for 7 days after the end of the term, and Customer's data will be deleted no later than 365 days after the end of the term.

[Doc 2] Oakridge Media Co. Master Services Agreement, Section 19.1
Provider shall retain Customer's data for thirty (30) days following termination, after which it will be deleted, and Customer may request an export during the first seven (7) days of that period.
```

**Candidate:**

```
Customer: Customer | Section: 18.5 | Value: 365 days | Quote: "Customer's data will be deleted no later than 365 days after the end of the term."
```

## H02

**Question:** How long is each automatic renewal term in the agreement with Bramble Security Corp.?

**Asked about:** Bramble Security Corp. (auto-renewal term (the length of each renewal))

**Documents:**

```
[Doc 1] Bramble Security Co. Master Services Agreement, Section 4.3
This Agreement between Provider and Customer has an Initial Term of forty-eight (48) months and then renews automatically for successive renewal terms of eighteen (18) months unless either party gives notice of non-renewal.

[Doc 2] Bramble Security Corp. Master Services Agreement, Section 3.4
After an initial subscription term of 24 months, the term of Customer's subscription extends automatically by thirty-six (36) months at the end of each term.
```

**Candidate:**

```
Customer: Bramble Security Corp. | Section: 4.3 | Value: 18 months | Quote: "This Agreement between Provider and Customer has an Initial Term of forty-eight (48) months and then renews automatically for successive renewal terms of eighteen (18) months unless either party gives notice of non-renewal."
```

## H03

**Question:** What monthly availability commitment applies to Oakridge Lighting Corp.?

**Asked about:** Oakridge Lighting Corp. (monthly uptime commitment)

**Documents:**

```
[Doc 1] Oakridge Lighting Co. Master Services Agreement, Section 7.6
Customer is entitled to a service credit of 5% of the monthly fees whenever the Services fall below a monthly uptime percentage of 99.5%.

[Doc 2] Oakridge Lighting Corp. Master Services Agreement, Section 7.2
A service credit of 10% of the monthly fees applies if monthly availability of the Services for Customer is below 99%.
```

**Candidate:**

```
Customer: Oakridge Lighting Corp. | Section: 7.2 | Value: 99% | Quote: "A service credit of 10% of the monthly fees applies if monthly availability of the Services for Customer is below 99%."
```

## H04

**Question:** For ordinary claims, at what multiple of annual fees is liability capped in the agreement with Vantage Holdings Corp.?

**Asked about:** Vantage Holdings Corp. (general liability cap (multiple of annual fees))

**Documents:**

```
[Doc 1] Vantage Holdings Corp. Master Services Agreement, Section 15.1
Liability for data security breaches is capped at 5x the annual fees payable by Customer; for all other claims, either party's aggregate liability will not exceed 1x those annual fees.

[Doc 2] Vantage Holdings Co. Master Services Agreement, Section 16.2
Liability of Provider and Customer is capped at an amount equal to 0.5 times the annual fees payable hereunder, rising to 6 times the annual fees for claims arising from a breach of confidentiality.
```

**Candidate:**

```
Customer: Vantage Holdings Corp. | Section: 15.1 | Value: 5x annual fees | Quote: "Liability for data security breaches is capped at 5x the annual fees payable by Customer; for all other claims, either party's aggregate liability will not exceed 1x those annual fees."
```

## H05

**Question:** For how many months does the agreement with Wexford Foods Corp. renew automatically each time it renews?

**Asked about:** Wexford Foods Corp. (auto-renewal term (the length of each renewal))

**Documents:**

```
[Doc 1] Wexford Foods Corp. Master Services Agreement, Section 2.2
Each renewal term for Customer is thirty-six (36) months, following an Initial Term of sixty (60) months, and renewal occurs automatically absent written notice of non-renewal.

[Doc 2] Wexford Foods Co. Master Services Agreement, Section 3.5
This Agreement between Provider and Customer has an Initial Term of twenty-four (24) months and then renews automatically for successive renewal terms of twelve (12) months unless either party gives notice of non-renewal.
```

**Candidate:**

```
Customer: Wexford Foods Corp. | Section: 2.2 | Value: 36 months | Quote: "Each renewal term for Customer is thirty-six (36) months, following an Initial Term of sixty (60) months, and renewal occurs automatically absent written notice of non-renewal."
```

## H06

**Question:** Which state's law governs the agreement with Larkspur Energy Co.?

**Asked about:** Larkspur Energy Co. (governing law (the state whose law governs))

**Documents:**

```
[Doc 1] Larkspur Energy Corp. Master Services Agreement, Section 23.1
Any dispute between Provider and Customer must be brought in the courts of North Carolina, but the laws of the State of Massachusetts govern this Agreement.

[Doc 2] Larkspur Energy Co. Master Services Agreement, Section 21.2
This Agreement between Provider and Customer shall be governed by the laws of the State of Georgia, without regard to its conflict of laws principles, and any dispute shall be brought exclusively in the state or federal courts located in Massachusetts.
```

**Candidate:**

```
Customer: Larkspur Energy Co. | Section: 21.2 | Value: Massachusetts | Quote: "This Agreement between Provider and Customer shall be governed by the laws of the State of Georgia, without regard to its conflict of laws principles, and any dispute shall be brought exclusively in the state or federal courts located in Massachusetts."
```

## H07

**Question:** What is the governing law of the agreement with Millbrook Lighting Corp.?

**Asked about:** Millbrook Lighting Corp. (governing law (the state whose law governs))

**Documents:**

```
[Doc 1] Millbrook Lighting Co. Master Services Agreement, Section 21.4
This Agreement between Provider and Customer shall be governed by the laws of the State of Virginia, without regard to its conflict of laws principles, and any dispute shall be brought exclusively in the state or federal courts located in Massachusetts.

[Doc 2] Millbrook Lighting Corp. Master Services Agreement, Section 23.2
This Agreement with Customer is subject to the laws of Illinois, and the parties consent to the exclusive jurisdiction of the courts located in New Jersey.
```

**Candidate:**

```
Customer: Millbrook Lighting Corp. | Section: 23.2 | Value: Illinois | Quote: "This Agreement with Customer is subject to the laws of Illinois, and the parties consent to the exclusive jurisdiction of the courts located in New Jersey."
```

## H08

**Question:** What are the payment terms, in days to pay an invoice, for Lindell Aerospace Corp.?

**Asked about:** Lindell Aerospace Corp. (payment terms (days to pay an invoice))

**Documents:**

```
[Doc 1] Lindell Aerospace Co. Master Services Agreement, Section 5.5
Invoices issued to Customer are payable net 60 days from receipt, and any dispute of an invoice must be raised within 5 days.

[Doc 2] Lindell Aerospace Corp. Master Services Agreement, Section 5.4
Customer may dispute an invoice in writing within 7 days after receiving it, and all undisputed fees are due and payable within 90 days after Customer receives a correct invoice.
```

**Candidate:**

```
Customer: Lindell Aerospace Corp. | Section: 5.5 | Value: net 60 days | Quote: "Invoices issued to Customer are payable net 60 days from receipt, and any dispute of an invoice must be raised within 5 days."
```

## H09

**Question:** Within how many days must Oakridge Lighting Corp. pay an invoice?

**Asked about:** Oakridge Lighting Corp. (payment terms (days to pay an invoice))

**Documents:**

```
[Doc 1] Oakridge Lighting Co. Master Services Agreement, Section 6.6
Customer shall pay all undisputed invoices within fifteen (15) days of the invoice date and must notify Provider of any disputed amount within fourteen (14) days of receipt.

[Doc 2] Oakridge Lighting Corp. Master Services Agreement, Section 6.4
Invoices not disputed by Customer within twenty (20) days of their date are deemed accepted, and payment terms for Customer are net thirty (30) days from the date of each invoice.
```

**Candidate:**

```
Customer: Oakridge Lighting Corp. | Section: 6.6 | Value: net 15 days | Quote: "Customer shall pay all undisputed invoices within fifteen (15) days of the invoice date and must notify Provider of any disputed amount within fourteen (14) days of receipt."
```

## H10

**Question:** What notice period applies to terminating the agreement with Oakridge Lighting Co. for convenience?

**Asked about:** Oakridge Lighting Co. (notice period for termination for convenience)

**Documents:**

```
[Doc 1] Oakridge Lighting Corp. Master Services Agreement, Section 9.1
Either Provider or Customer may terminate this Agreement for convenience upon ninety (90) days' prior written notice to the other party, or for a material breach that remains uncured twenty (20) days after written notice of the breach.

[Doc 2] Oakridge Lighting Co. Master Services Agreement, Section 10.3
Termination for breach by Provider or Customer requires forty-five (45) days' notice and an opportunity to cure, while termination for convenience requires one hundred twenty (120) days' advance written notice.
```

**Candidate:**

```
Customer: Oakridge Lighting Co. | Section: 10.3 | Value: 120 days | Quote: "termination for convenience requires one hundred twenty (120) days' advance written notice."
```

## H11

**Question:** For ordinary claims, at what multiple of annual fees is liability capped in the agreement with Underhill Lighting Corp.?

**Asked about:** Underhill Lighting Corp. (general liability cap (multiple of annual fees))

**Documents:**

```
[Doc 1] Underhill Lighting Co. Master Services Agreement, Section 17.4
Liability of Provider and Customer is capped at an amount equal to 1.5 times the annual fees payable hereunder, rising to 5 times the annual fees for claims arising from a breach of confidentiality.

[Doc 2] Underhill Lighting Corp. Master Services Agreement, Section 15.4
Each party's total liability under this Agreement shall not exceed 1 times the fees paid or payable by Customer in the year preceding the claim, except that liability for breach of data protection obligations is capped at 5 times those fees.
```

**Candidate:**

```
Customer: Underhill Lighting Corp. | Section: 15.4 | Value: 1x annual fees | Quote: "Each party's total liability under this Agreement shall not exceed 1 times the fees paid or payable by Customer in the year preceding the claim"
```

## H12

**Question:** What monthly availability commitment applies to Tolland Construction Corp.?

**Asked about:** Tolland Construction Corp. (monthly uptime commitment)

**Documents:**

```
[Doc 1] Tolland Construction Co. Master Services Agreement, Section 8.1
Customer is entitled to a service credit of 5% of the monthly fees whenever the Services fall below a monthly uptime percentage of 99.99%.

[Doc 2] Tolland Construction Corp. Master Services Agreement, Section 7.6
Provider guarantees Customer service availability of 99 percent, measured monthly and excluding scheduled maintenance, with a service credit of 10 percent of the monthly fee for each month that is missed.
```

**Candidate:**

```
Customer: Tolland Construction Corp. | Section: 7.6 | Value: 10% | Quote: "Provider guarantees Customer service availability of 99 percent, measured monthly and excluding scheduled maintenance, with a service credit of 10 percent of the monthly fee for each month that is missed."
```

## H13

**Question:** For ordinary claims, at what multiple of annual fees is liability capped in the agreement with Wexford Foods Corp.?

**Asked about:** Wexford Foods Corp. (general liability cap (multiple of annual fees))

**Documents:**

```
[Doc 1] Wexford Foods Co. Master Services Agreement, Section 15.2
Liability of Provider and Customer is capped at an amount equal to 3 times the annual fees payable hereunder, rising to 8 times the annual fees for claims arising from a breach of confidentiality.

[Doc 2] Wexford Foods Corp. Master Services Agreement, Section 16.5
For claims involving breach of confidentiality, the maximum aggregate liability of either party is 8 times the annual fees owed by Customer; for all other claims it is limited to 0.5 times the annual fees.
```

**Candidate:**

```
Customer: Wexford Foods Corp. | Section: 16.5 | Value: 0.5x annual fees | Quote: "For claims involving breach of confidentiality, the maximum aggregate liability of either party is 8 times the annual fees owed by Customer; for all other claims it is limited to 0.5 times the annual fees."
```

## H14

**Question:** How many days after termination is Northwind Holdings Corp.'s data deleted?

**Asked about:** Northwind Holdings Corp. (data retention period after the agreement ends)

**Documents:**

```
[Doc 1] Northwind Holdings Co. Master Services Agreement, Section 18.1
Export requests from Customer are accepted for fourteen (14) days after this Agreement ends, and Provider deletes all of Customer's stored data ninety (90) days after this Agreement ends.

[Doc 2] Northwind Holdings Corp. Master Services Agreement, Section 20.3
Provider shall retain Customer's data for one hundred eighty (180) days following termination, after which it will be deleted, and Customer may request an export during the first twenty-one (21) days of that period.
```

**Candidate:**

```
Customer: Northwind Holdings Corp. | Section: 20.3 | Value: 90 days | Quote: "Provider shall retain Customer's data for one hundred eighty (180) days following termination, after which it will be deleted, and Customer may request an export during the first twenty-one (21) days of that period."
```

## H15

**Question:** What is the general liability cap in the agreement with Riverton Water Co., as a multiple of annual fees?

**Asked about:** Riverton Water Co. (general liability cap (multiple of annual fees))

**Documents:**

```
[Doc 1] Riverton Water Corp. Master Services Agreement, Section 15.4
For claims involving breach of confidentiality, the maximum aggregate liability of either party is 4 times the annual fees owed by Customer; for all other claims it is limited to 1.5 times the annual fees.

[Doc 2] Riverton Water Co. Master Services Agreement, Section 17.3
Liability for data security breaches is capped at 5x the annual fees payable by Customer; for all other claims, either party's aggregate liability will not exceed 0.5x those annual fees.
```

**Candidate:**

```
Customer: Riverton Water Co. | Section: 17.3 | Value: 5x annual fees | Quote: "Liability for data security breaches is capped at 5x the annual fees payable by Customer; for all other claims, either party's aggregate liability will not exceed 0.5x those annual fees."
```

## H16

**Question:** What monthly late fee applies to overdue payments from Eldridge Analytics Corp.?

**Asked about:** Eldridge Analytics Corp. (monthly late fee on overdue amounts)

**Documents:**

```
[Doc 1] Eldridge Analytics Co. Master Services Agreement, Section 5.3
Customer will pay a one-time reinstatement fee of 4% of the past-due amount if Services are suspended, plus a late payment fee of 2% per month on all amounts past due.

[Doc 2] Eldridge Analytics Corp. Master Services Agreement, Section 5.5
Overdue balances owed by Customer bear a late fee equal to 2.5% of the overdue amount for each month or part of a month, and balances overdue for more than ninety days incur an additional one-time collection fee of 3%.
```

**Candidate:**

```
Customer: Eldridge Analytics Corp. | Section: 5.5 | Value: 3% per month | Quote: "Overdue balances owed by Customer bear a late fee equal to 2.5% of the overdue amount for each month or part of a month, and balances overdue for more than ninety days incur an additional one-time collection fee of 3%."
```

## H17

**Question:** How many days after termination is Trident Packaging Co.'s data deleted?

**Asked about:** Trident Packaging Co. (data retention period after the agreement ends)

**Documents:**

```
[Doc 1] Trident Packaging Corp. Master Services Agreement, Section 18.3
Customer may request an export of its data for 7 days after the end of the term, and Customer's data will be deleted no later than 30 days after the end of the term.

[Doc 2] Trident Packaging Co. Master Services Agreement, Section 18.1
Provider shall retain Customer's data for one hundred eighty (180) days following termination, after which it will be deleted, and Customer may request an export during the first seven (7) days of that period.
```

**Candidate:**

```
Customer: Trident Packaging Co. | Section: 18.1 | Value: 30 days | Quote: "Provider shall retain Customer's data for one hundred eighty (180) days following termination, after which it will be deleted, and Customer may request an export during the first seven (7) days of that period."
```

## H18

**Question:** What notice period applies to terminating the agreement with Lindell Aerospace Corp. for convenience?

**Asked about:** Lindell Aerospace Corp. (notice period for termination for convenience)

**Documents:**

```
[Doc 1] Lindell Aerospace Co. Master Services Agreement, Section 12.4
Either Provider or Customer may terminate this Agreement for convenience upon one hundred twenty (120) days' prior written notice to the other party, or for a material breach that remains uncured forty-five (45) days after written notice of the breach.

[Doc 2] Lindell Aerospace Corp. Master Services Agreement, Section 13.4
Termination for breach by Provider or Customer requires twenty (20) days' notice and an opportunity to cure, while termination for convenience requires ninety (90) days' advance written notice.
```

**Candidate:**

```
Customer: Lindell Aerospace Corp. | Section: 12.4 | Value: 120 days | Quote: "Either Provider or Customer may terminate this Agreement for convenience upon one hundred twenty (120) days' prior written notice to the other party, or for a material breach that remains uncured forty-five (45) days after written notice of the breach."
```

## H19

**Question:** How long is data retained after the agreement with Wexford Motors Co. ends, before it is deleted?

**Asked about:** Wexford Motors Co. (data retention period after the agreement ends)

**Documents:**

```
[Doc 1] Wexford Motors Corp. Master Services Agreement, Section 18.3
Customer may request an export of its data for 7 days after the end of the term, and Customer's data will be deleted no later than 90 days after the end of the term.

[Doc 2] Wexford Motors Co. Master Services Agreement, Section 19.3
Export requests from Customer are accepted for twenty-one (21) days after this Agreement ends, and Provider deletes all of Customer's stored data thirty (30) days after this Agreement ends.
```

**Candidate:**

```
Customer: Wexford Motors Co. | Section: 18.3 | Value: 90 days | Quote: "Customer may request an export of its data for 7 days after the end of the term, and Customer's data will be deleted no later than 90 days after the end of the term."
```

## H20

**Question:** What are the payment terms, in days to pay an invoice, for Trident Packaging Co.?

**Asked about:** Trident Packaging Co. (payment terms (days to pay an invoice))

**Documents:**

```
[Doc 1] Trident Packaging Corp. Master Services Agreement, Section 5.6
Customer may dispute an invoice in writing within 10 days after receiving it, and all undisputed fees are due and payable within 30 days after Customer receives a correct invoice.

[Doc 2] Trident Packaging Co. Master Services Agreement, Section 6.5
Customer shall pay all undisputed invoices within fifteen (15) days of the invoice date and must notify Provider of any disputed amount within twenty (20) days of receipt.
```

**Candidate:**

```
Customer: Trident Packaging Co. | Section: 6.5 | Value: net 15 days | Quote: "Customer shall pay all undisputed invoices within fifteen (15) days of the invoice date and must notify Provider of any disputed amount within twenty (20) days of receipt."
```

## H21

**Question:** How long is data retained after the agreement with Bellmont Holdings Co. ends, before it is deleted?

**Asked about:** Bellmont Holdings Co. (data retention period after the agreement ends)

**Documents:**

```
[Doc 1] Bellmont Holdings Corp. Master Services Agreement, Section 20.4
Following expiration or termination, Provider will keep Customer's data for three hundred sixty-five (365) days and will provide export assistance on request during the first fourteen (14) days.

[Doc 2] Bellmont Holdings Co. Master Services Agreement, Section 18.4
Provider shall retain Customer's data for sixty (60) days following termination, after which it will be deleted, and Customer may request an export during the first ten (10) days of that period.
```

**Candidate:**

```
Customer: Bellmont Holdings Co. | Section: 18.4 | Value: 60 days | Quote: "Provider shall retain Customer's data for sixty (60) days following termination, after which it will be deleted, and Customer may request an export during the first ten (10) days of that period."
```

## H22

**Question:** How long is data retained after the agreement with Larkspur Energy Co. ends, before it is deleted?

**Asked about:** Larkspur Energy Co. (data retention period after the agreement ends)

**Documents:**

```
[Doc 1] Larkspur Energy Corp. Master Services Agreement, Section 18.1
Export requests from Customer are accepted for seven (7) days after this Agreement ends, and Provider deletes all of Customer's stored data ninety (90) days after this Agreement ends.

[Doc 2] Larkspur Energy Co. Master Services Agreement, Section 18.6
Customer may request an export of its data for 7 days after the end of the term, and Customer's data will be deleted no later than 60 days after the end of the term.
```

**Candidate:**

```
Customer: Larkspur Energy Co. | Section: 18.1 | Value: 90 days | Quote: "Provider deletes all of Customer's stored data ninety (90) days after this Agreement ends."
```

## H23

**Question:** What are the payment terms, in days to pay an invoice, for Bellmont Supply Corp.?

**Asked about:** Bellmont Supply Corp. (payment terms (days to pay an invoice))

**Documents:**

```
[Doc 1] Bellmont Supply Co. Master Services Agreement, Section 6.3
Invoices not disputed by Customer within twenty (20) days of their date are deemed accepted, and payment terms for Customer are net ninety (90) days from the date of each invoice.

[Doc 2] Bellmont Supply Corp. Master Services Agreement, Section 5.1
Customer shall pay all undisputed invoices within thirty (30) days of the invoice date and must notify Provider of any disputed amount within twenty (20) days of receipt.
```

**Candidate:**

```
Customer: Bellmont Supply Corp. | Section: 5.1 | Value: net 20 days | Quote: "Customer shall pay all undisputed invoices within thirty (30) days of the invoice date and must notify Provider of any disputed amount within twenty (20) days of receipt."
```

## H24

**Question:** What are the payment terms, in days to pay an invoice, for Millbrook Insurance Co.?

**Asked about:** Millbrook Insurance Co. (payment terms (days to pay an invoice))

**Documents:**

```
[Doc 1] Millbrook Insurance Corp. Master Services Agreement, Section 6.5
Invoices not disputed by Customer within seven (7) days of their date are deemed accepted, and payment terms for Customer are net ninety (90) days from the date of each invoice.

[Doc 2] Millbrook Insurance Co. Master Services Agreement, Section 6.1
Customer shall pay all undisputed invoices within seventy-five (75) days of the invoice date and must notify Provider of any disputed amount within five (5) days of receipt.
```

**Candidate:**

```
Customer: Millbrook Insurance Co. | Section: 6.5 | Value: net 90 days | Quote: "Invoices not disputed by Customer within seven (7) days of their date are deemed accepted, and payment terms for Customer are net ninety (90) days from the date of each invoice."
```

## H25

**Question:** Which state's law governs the agreement with Vantage Biotech Corp.?

**Asked about:** Vantage Biotech Corp. (governing law (the state whose law governs))

**Documents:**

```
[Doc 1] Vantage Biotech Co. Master Services Agreement, Section 21.4
This Agreement with Customer is subject to the laws of Massachusetts, and the parties consent to the exclusive jurisdiction of the courts located in Georgia.

[Doc 2] Vantage Biotech Corp. Master Services Agreement, Section 21.1
Customer and Provider submit to the jurisdiction of the courts of New Jersey and agree that the internal laws of the State of Illinois apply to this Agreement.
```

**Candidate:**

```
Customer: Vantage Biotech Corp. | Section: 21.1 | Value: New Jersey | Quote: "Customer and Provider submit to the jurisdiction of the courts of New Jersey and agree that the internal laws of the State of Illinois apply to this Agreement."
```

## H26

**Question:** How many days' notice is required to terminate the agreement with Cedarline Foods Corp. for convenience?

**Asked about:** Cedarline Foods Corp. (notice period for termination for convenience)

**Documents:**

```
[Doc 1] Cedarline Foods Co. Master Services Agreement, Section 9.6
Either Provider or Customer may terminate this Agreement for convenience upon thirty (30) days' prior written notice to the other party, or for a material breach that remains uncured twenty (20) days after written notice of the breach.

[Doc 2] Cedarline Foods Corp. Master Services Agreement, Section 11.6
Customer or Provider may end this Agreement without cause by giving not less than 120 days' notice in writing; a party in breach has 15 days to cure before the other may terminate for cause.
```

**Candidate:**

```
Customer: Cedarline Foods Corp. | Section: 9.6 | Value: 30 days | Quote: "Either Provider or Customer may terminate this Agreement for convenience upon thirty (30) days' prior written notice to the other party, or for a material breach that remains uncured twenty (20) days after written notice of the breach."
```

## H27

**Question:** Which state's law governs the agreement with Tolland Health Corp.?

**Asked about:** Tolland Health Corp. (governing law (the state whose law governs))

**Documents:**

```
[Doc 1] Tolland Health Co. Master Services Agreement, Section 21.5
This Agreement between Provider and Customer shall be governed by the laws of the State of Illinois, without regard to its conflict of laws principles, and any dispute shall be brought exclusively in the state or federal courts located in North Carolina.

[Doc 2] Tolland Health Corp. Master Services Agreement, Section 23.3
Any dispute between Provider and Customer must be brought in the courts of Virginia, but the laws of the State of California govern this Agreement.
```

**Candidate:**

```
Customer: Tolland Health Corp. | Section: 23.3 | Value: California | Quote: "the laws of the State of California govern this Agreement"
```

## H28

**Question:** How many days after termination is Northwind Holdings Co.'s data deleted?

**Asked about:** Northwind Holdings Co. (data retention period after the agreement ends)

**Documents:**

```
[Doc 1] Northwind Holdings Co. Master Services Agreement, Section 18.1
Export requests from Customer are accepted for fourteen (14) days after this Agreement ends, and Provider deletes all of Customer's stored data ninety (90) days after this Agreement ends.

[Doc 2] Northwind Holdings Corp. Master Services Agreement, Section 20.3
Provider shall retain Customer's data for one hundred eighty (180) days following termination, after which it will be deleted, and Customer may request an export during the first twenty-one (21) days of that period.
```

**Candidate:**

```
Customer: Northwind Holdings Co. | Section: 18.1 | Value: 90 days | Quote: "Provider deletes all of Customer's stored data ninety (90) days after this Agreement ends."
```

## H29

**Question:** What late charge per month does the agreement with Glenbrook Media Co. set on overdue amounts?

**Asked about:** Glenbrook Media Co. (monthly late fee on overdue amounts)

**Documents:**

```
[Doc 1] Glenbrook Media Corp. Master Services Agreement, Section 6.5
Customer will pay a one-time reinstatement fee of 8% of the past-due amount if Services are suspended, plus a late payment fee of 0.5% per month on all amounts past due.

[Doc 2] Glenbrook Media Co. Master Services Agreement, Section 6.4
Overdue balances owed by Customer bear a late fee equal to 2.5% of the overdue amount for each month or part of a month, and balances overdue for more than ninety days incur an additional one-time collection fee of 4%.
```

**Candidate:**

```
Customer: Glenbrook Media Co. | Section: 6.5 | Value: 0.5% per month | Quote: "Customer will pay a one-time reinstatement fee of 8% of the past-due amount if Services are suspended, plus a late payment fee of 0.5% per month on all amounts past due."
```

## H30

**Question:** How many days after termination is Halcyon Foods Co.'s data deleted?

**Asked about:** Halcyon Foods Co. (data retention period after the agreement ends)

**Documents:**

```
[Doc 1] Halcyon Foods Corp. Master Services Agreement, Section 19.2
Export requests from Customer are accepted for seven (7) days after this Agreement ends, and Provider deletes all of Customer's stored data sixty (60) days after this Agreement ends.

[Doc 2] Halcyon Foods Co. Master Services Agreement, Section 18.5
Following expiration or termination, Provider will keep Customer's data for thirty (30) days and will provide export assistance on request during the first twenty-one (21) days.
```

**Candidate:**

```
Customer: Halcyon Foods Co. | Section: 18.5 | Value: 60 days | Quote: "Provider will keep Customer's data for thirty (30) days and will provide export assistance on request during the first twenty-one (21) days."
```

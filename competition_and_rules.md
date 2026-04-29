SPR 2026 Mammography Report Classification
In this challenge, you are tasked with creating solutions that can predict the BI-RADS Category from the mammography report findings.


SPR 2026 Mammography Report Classification

Submit Prediction
Overview
The Radiology Society of São Paulo (SPR - Sociedade Paulista de Radiologia) is organizing an Artificial Intelligence Challenge for Breast Cancer. All healthcare professionals and data scientists worldwide are invited to participate.

The challenge is to create a solution that accurately predicts the BI-RADS Category from the findings section of mammography reports. The mammography report usually contains three sections: indication (reason the exam was performed), findings (description of the images read by radiologists), and impression (the BI-RADS is stated in this section). The dataset will not contain the impression, as it defines the target. To support this initiative, SPR has partnered with institutions that have donated thousands of mammography reports, enabling participants to develop and test artificial intelligence algorithms to enhance breast cancer care.

This initiative aims to advance AI-driven mammography analysis, foster scientific and educational activities in the Radiology and Diagnostic Imaging community, and encourage research on imaging biomarkers.

The top three winners of the competition will be acknowledged during Jornada Paulista de Radiologia (JPR) 2026. All participants are invited to register and participate in JPR.

About SPR
For 57 years, SPR has promoted scientific updating and continuing education within the highest principles of professionalism.

With an eye on the future, the organization is often looking to bring dynamism to its work and great prominence to everyone in its community, aiming to be well-recognized nationally and intentionally.

SPR is responsible for the São Paulo Radiological Meeting (JPR), its most significant event, and is also considered the largest congress of the specialty in Latin America.

JPR2026 will take place in the Transamerica Expo Center in São Paulo - SP, on April 30-May 3.

Start

13 hours ago
Close
2 months to go
Description
Description
Mammography is one of the most effective tools for the early detection of breast cancer. Radiologists describe mammographic findings in structured narrative reports, and assign a BI-RADS® (Breast Imaging Reporting and Data System) category to indicate the level of suspicion for malignancy and the recommended clinical management.

In this competition, you will develop models that predict the BI-RADS classification given the mammography report text, excluding the impression/conclusion section. The goal is to teach models to infer the underlying diagnostic reasoning from the descriptive content of the report — simulating a system that can classify cases based on textual findings alone.

What is BI-RADS?
The Breast Imaging Reporting and Data System (BI-RADS) was developed by the American College of Radiology (ACR) to standardize mammography reporting and reduce ambiguity between radiologists and referring clinicians. The BI-RADS category reflects both imaging appearance and clinical context, ranging from negative exams to confirmed malignancies.

The standard BI-RADS categories are:

Category	Description	Typical Management
0	Incomplete – Need additional imaging evaluation	Recall for additional imaging
1	Negative	Routine screening
2	Benign finding(s)	Routine screening
3	Probably benign	Short-interval follow-up suggested
4	Suspicious abnormality	Consider biopsy
5	Highly suggestive of malignancy	Appropriate action should be taken
6	Known biopsy-proven malignancy	Surgical or oncologic treatment
Reference: https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/BI-RADS

The Challenge
Your task is to predict the BI-RADS category for each mammogram exam using only the text of the radiology report (excluding the impression section).

Each report includes descriptive findings such as breast composition, presence of calcifications or masses, asymmetries, and associated features. The impression or assessment section — which explicitly contains the BI-RADS category — has been removed to ensure the model must reason from the findings themselves.

Participants will receive a training set of reports with their corresponding BI-RADS labels and a test set without labels. Your model should output a predicted BI-RADS category for each test report.

Why This Matters
Predicting BI-RADS from descriptive findings is a step toward developing decision-support systems that can:

Assist radiologists in maintaining consistency across reports
Enable automated quality control of breast imaging reports
Provide educational feedback for trainees
Support large-scale research in breast imaging and natural language processing (NLP)
Evaluation
Submissions are evaluated on F1-score with average='macro' between the predicted class and the observed target.

Submission File
For each ID in the test set, you must predict a probability for the target variable. The file should contain a header and have the following format:

ID,target
1,6
2,4
3,1
4,2
etc.
The target is the BI-RADS Category (possible values range from 0 to 6)


Dataset Description
⚠️Attention⚠️
Imaging studies used in this Challenge have been contributed by several sources and are de-identified patient data, meaning that the contributing institutions have taken reasonable care to remove from them all personally identifiable information. As a participant in the Competition, you agree 1) not to make copies of, or in any way redistribute, any of the data made available to you, 2) not to attempt to re-identify any personal information based on the data, 3) not to attempt to probe the test set's labels, and 4) to notify the Competition organizers of any personally identifiable information you encounter in the data by sending an email to desafio.ia@spr.org.br. If you find the identity of any person in the dataset, do not post a message to the Kaggle community discussion forums. This is intended to mitigate any potential identifiable data breach. To participate in this competition, you abide by these terms and agree to do your best to guarantee the privacy of any potentially identifiable subject.

Dataset Description – SPR 2026 BI-RADS Report NLP Challenge
This dataset contains de-identified mammography radiology reports collected from multiple Brazilian institutions. The goal of the challenge is to predict the final BI-RADS category (0–6) from the text of the report.

Unlike previous editions, this challenge does not include images. All information is derived from the report text.

BI-RADS Target
The target is a multiclass classification problem with seven classes:

0 – Incomplete, needs additional imaging
1 – Negative
2 – Benign finding
3 – Probably benign, short-interval follow-up suggested
4 – Suspicious abnormality (biopsy should be considered)
5 – Highly suggestive of malignancy
6 – Known biopsy-proven malignancy
The label was extracted from the impression / conclusion section of the original report.

Report Structure
The reports in this dataset typically follow three main sections:

Indication / Reason for Exam – why the exam was performed (screening, clinical complaint, asymmetry on prior, etc.).
Findings – description of the mammographic findings by the radiologist, often using the BI-RADS lexicon and mentioning laterality.
Impression / Conclusion – final BI-RADS category (0–6) and, when applicable, a recommendation (additional views, US, MRI, 6-month follow-up, biopsy).
For the entire dataset we provide only the indication and findings, because the impression contains the exact target to be predicted. The target is encoded in the target column only for the training set.

Files
train.csv
Contains the labeled examples.

Columns:

id – unique identifier of the report.
report – radiology report text including indication and findings without impression.
target – integer BI-RADS category in {0,1,2,3,4,5,6}
Example:

id,report,target
000001,"INDICATION: Screening. FINDINGS: ... IMPRESSION: BI-RADS 2 - benign finding.",2
test.csv
Contains the reports for which you must predict the BI-RADS.

id
report – contains only the indication and findings; the impression/conclusion was removed because it is the target.
submission.csv
File to submit to Kaggle.

id
target – predicted BI-RADS class, one of 0,1,2,3,4,5,6
Example:

```csv id,target Acc1,2 Acc2,0 Acc3,4

Rules
No manual labeling of the test set. You may not read test reports and submit human BI-RADS.

Data is de-identified. Do not attempt re-identification.

Final solution must be open-sourced in the discussion forum (code + preprocessing + model weights or reproducible training).

External data/models must follow the competition’s final rules and be declared.


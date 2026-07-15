import torch
from transformers import ( AutoTokenizer,AutoModelForCausalLM,
    Trainer,TrainingArguments,DataCollatorForLanguageModeling
)


model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


model = AutoModelForCausalLM.from_pretrained(
    model_name
)

import pandas as pd

data = [
    ["What is a bank?", "A bank is a financial institution that accepts deposits, provides loans, and offers financial services."],
    ["How can I open a bank account?", "You can open a bank account by visiting a bank branch or applying online with valid KYC documents."],
    ["What documents are required to open an account?", "You need identity proof, address proof, passport-size photographs, and PAN/Aadhaar as per bank requirements."],
    ["What is a savings account?", "A savings account is used to securely save money while earning interest."],
    ["What is a current account?", "A current account is designed for businesses with unlimited transactions and usually no interest."],
    ["What is the minimum balance?", "The minimum balance depends on the type of account and bank policies."],
    ["How can I check my account balance?", "You can check your balance using mobile banking, internet banking, ATM, SMS banking, or passbook."],
    ["What is internet banking?", "Internet banking allows customers to access banking services online."],
    ["What is mobile banking?", "Mobile banking lets you perform banking transactions using a smartphone application."],
    ["How do I activate mobile banking?", "Download the bank's app, register with your account details, and complete OTP verification."],
    ["How can I reset my internet banking password?", "Use the 'Forgot Password' option or visit your bank branch for assistance."],
    ["What is an ATM?", "An ATM is an Automated Teller Machine used for cash withdrawals and other banking services."],
    ["How do I apply for an ATM card?", "You can apply through internet banking, mobile banking, or by visiting your branch."],
    ["What should I do if my ATM card is lost?", "Immediately block your card using mobile banking, internet banking, or customer care."],
    ["How do I change my ATM PIN?", "You can change it at an ATM or through internet/mobile banking."],
    ["What is UPI?", "UPI is a Unified Payments Interface that enables instant bank-to-bank money transfers."],
    ["How do I create a UPI ID?", "Register on a UPI-enabled app and link your bank account."],
    ["How can I transfer money using UPI?", "Enter the recipient's UPI ID, amount, and authenticate using your UPI PIN."],
    ["What is NEFT?", "NEFT is a nationwide electronic funds transfer system."],
    ["What is RTGS?", "RTGS is used for high-value real-time fund transfers."],
    ["What is IMPS?", "IMPS provides instant 24x7 money transfer services."],
    ["What are bank holidays?", "Bank holidays are days when banks remain closed as per government notifications."],
    ["How can I update my mobile number?", "Submit a request through internet banking or visit your branch."],
    ["How do I update my address?", "Submit valid address proof at your branch or through online banking if available."],
    ["How can I update my PAN?", "Visit your branch or use online banking to update PAN details."],
    ["What is KYC?", "KYC means Know Your Customer, a mandatory identity verification process."],
    ["Why is KYC important?", "It helps banks verify customer identity and prevent fraud."],
    ["How often should KYC be updated?", "As required by RBI guidelines or when your details change."],
    ["What is a fixed deposit?", "A fixed deposit is an investment where money is deposited for a fixed period at a fixed interest rate."],
    ["Can I withdraw a fixed deposit early?", "Yes, but premature withdrawal charges may apply."],
    ["What is a recurring deposit?", "A recurring deposit allows you to save a fixed amount every month."],
    ["How do I apply for a loan?", "You can apply online or visit your bank with required documents."],
    ["What types of loans are available?", "Home, personal, education, vehicle, and business loans are commonly available."],
    ["What is EMI?", "EMI stands for Equated Monthly Installment used to repay loans."],
    ["How is EMI calculated?", "EMI depends on the loan amount, interest rate, and tenure."],
    ["Can I prepay my loan?", "Yes, subject to the bank's loan terms and conditions."],
    ["What is a credit card?", "A credit card allows you to borrow money up to a credit limit."],
    ["What is a debit card?", "A debit card allows spending directly from your bank account."],
    ["How can I apply for a credit card?", "Apply online or visit your bank branch."],
    ["What should I do if my credit card is stolen?", "Block it immediately and report the loss to the bank."],
    ["How do I pay my credit card bill?", "You can pay through internet banking, UPI, NEFT, or auto-debit."],
    ["What is the credit limit?", "The maximum amount you can spend using your credit card."],
    ["What happens if I miss my credit card payment?", "Late payment charges and interest may apply."],
    ["How do I block my debit card?", "Use mobile banking, internet banking, or contact customer care."],
    ["How do I unblock my debit card?", "Contact your bank or use the banking app if the feature is available."],
    ["What is net banking?", "Net banking provides online access to banking services."],
    ["How can I register for net banking?", "Visit your bank's website and complete registration."],
    ["How can I download my bank statement?", "Download it through internet banking or mobile banking."],
    ["How can I get a passbook?", "Visit your branch and request a passbook."],
    ["How do I update my passbook?", "Use the passbook printing kiosk or visit your branch."],
    ["What is a cheque?", "A cheque is a written order instructing a bank to pay money."],
    ["How do I apply for a cheque book?", "Apply through internet banking, mobile banking, or your branch."],
    ["What is cheque clearance?", "It is the process of transferring funds after cheque verification."],
    ["How long does cheque clearance take?", "Usually 1 to 3 working days."],
    ["What is account freezing?", "A bank may freeze an account due to legal or compliance reasons."],
    ["How do I close my bank account?", "Submit an account closure form and clear all dues."],
    ["Can I have multiple bank accounts?", "Yes, you can have multiple accounts in the same or different banks."],
    ["What is IFSC code?", "IFSC identifies a specific bank branch for electronic transfers."],
    ["What is MICR code?", "MICR is used for processing cheques."],
    ["Where can I find my IFSC code?", "On your cheque book, passbook, or bank website."],
    ["What is SMS banking?", "SMS banking provides banking services via text messages."],
    ["How can I activate SMS alerts?", "Register through internet banking or your bank branch."],
    ["What is OTP?", "OTP is a One-Time Password used for secure authentication."],
    ["Why did I not receive an OTP?", "Check your network, registered mobile number, or contact the bank."],
    ["How can I change my registered email?", "Visit your branch or update through online banking."],
    ["What is a nominee?", "A nominee is the person authorized to receive account funds after the account holder's death."],
    ["Can I change my nominee?", "Yes, by submitting a nominee update request."],
    ["What is account interest?", "Interest is the money earned on your savings or deposits."],
    ["How is savings account interest calculated?", "It is calculated based on the daily closing balance."],
    ["What is overdraft?", "An overdraft allows you to withdraw more money than your account balance."],
    ["What are banking charges?", "Banks may charge fees for certain services like ATM withdrawals or account maintenance."],
    ["How can I avoid banking fraud?", "Never share your OTP, PIN, password, or CVV with anyone."],
    ["What is phishing?", "Phishing is an online fraud where criminals steal personal information."],
    ["What should I do if I receive a fake bank call?", "Do not share confidential information and report it to the bank."],
    ["Can the bank ask for my OTP?", "No, banks never ask for OTP, PIN, or passwords."],
    ["How can I report unauthorized transactions?", "Contact customer care immediately and block your account if necessary."],
    ["What is customer ID?", "A customer ID uniquely identifies a bank customer."],
    ["How do I find my customer ID?", "It is printed on your passbook, statement, or welcome kit."],
    ["What is a SWIFT code?", "A SWIFT code identifies banks for international money transfers."],
    ["Can I receive international transfers?", "Yes, using your account details and SWIFT code."],
    ["What is forex?", "Forex refers to foreign currency exchange services."],
    ["How do I apply for a locker?", "Visit your branch and submit a locker request."],
    ["What are locker charges?", "Charges vary depending on locker size and bank policy."],
    ["How do I report a failed ATM transaction?", "Contact customer care or raise a complaint through the banking app."],
    ["When will a failed ATM transaction be reversed?", "Usually within 5 to 7 working days."],
    ["What is doorstep banking?", "Doorstep banking provides selected banking services at your home."],
    ["What is digital banking?", "Digital banking allows customers to access banking services electronically."],
    ["How do I enable transaction alerts?", "Activate SMS or email alerts through your bank."],
    ["What is account maturity?", "It is the date when a fixed or recurring deposit completes its tenure."],
    ["Can I renew my fixed deposit?", "Yes, you can renew it upon maturity."],
    ["What is balance inquiry?", "Balance inquiry lets you check your account balance."],
    ["How can I contact customer care?", "Call the bank's toll-free number or use the official website."],
    ["How do I file a complaint?", "Use customer care, online grievance portal, or visit the branch."],
    ["How long does complaint resolution take?", "Most complaints are resolved within 7 working days."],
    ["What is banking customer support?", "It helps customers resolve banking-related issues."],
    ["Can I open an account online?", "Yes, many banks offer online account opening."],
    ["How can I download the banking app?", "Download it from the Google Play Store or Apple App Store."],
    ["Is mobile banking safe?", "Yes, if you use strong passwords and never share OTPs."],
    ["What should I do if I forget my UPI PIN?", "Reset it using your debit card details in the UPI app."],
    ["How do I deactivate mobile banking?", "Contact your bank or visit the branch to deactivate the service."]
]

# Convert to DataFrame
df = pd.DataFrame(data, columns=["Question", "Answer"])

# Display first 10 rows
print(df)

import pandas as pd

data = [
    ["What is a bank?", "A bank is a financial institution that accepts deposits, provides loans, and offers financial services."],
    ["How can I open a bank account?", "You can open a bank account by visiting a bank branch or applying online with valid KYC documents."],
    ["What documents are required to open an account?", "You need identity proof, address proof, passport-size photographs, and PAN/Aadhaar as per bank requirements."],
    ["What is a savings account?", "A savings account is used to securely save money while earning interest."],
    ["What is a current account?", "A current account is designed for businesses with unlimited transactions and usually no interest."],
    ["What is the minimum balance?", "The minimum balance depends on the type of account and bank policies."],
    ["How can I check my account balance?", "You can check your balance using mobile banking, internet banking, ATM, SMS banking, or passbook."],
    ["What is internet banking?", "Internet banking allows customers to access banking services online."],
    ["What is mobile banking?", "Mobile banking lets you perform banking transactions using a smartphone application."],
    ["How do I activate mobile banking?", "Download the bank's app, register with your account details, and complete OTP verification."],
    ["How can I reset my internet banking password?", "Use the 'Forgot Password' option or visit your bank branch for assistance."],
    ["What is an ATM?", "An ATM is an Automated Teller Machine used for cash withdrawals and other banking services."],
    ["How do I apply for an ATM card?", "You can apply through internet banking, mobile banking, or by visiting your branch."],
    ["What should I do if my ATM card is lost?", "Immediately block your card using mobile banking, internet banking, or customer care."],
    ["How do I change my ATM PIN?", "You can change it at an ATM or through internet/mobile banking."],
    ["What is UPI?", "UPI is a Unified Payments Interface that enables instant bank-to-bank money transfers."],
    ["How do I create a UPI ID?", "Register on a UPI-enabled app and link your bank account."],
    ["How can I transfer money using UPI?", "Enter the recipient's UPI ID, amount, and authenticate using your UPI PIN."],
    ["What is NEFT?", "NEFT is a nationwide electronic funds transfer system."],
    ["What is RTGS?", "RTGS is used for high-value real-time fund transfers."],
    ["What is IMPS?", "IMPS provides instant 24x7 money transfer services."],
    ["What are bank holidays?", "Bank holidays are days when banks remain closed as per government notifications."],
    ["How can I update my mobile number?", "Submit a request through internet banking or visit your branch."],
    ["How do I update my address?", "Submit valid address proof at your branch or through online banking if available."],
    ["How can I update my PAN?", "Visit your branch or use online banking to update PAN details."],
    ["What is KYC?", "KYC means Know Your Customer, a mandatory identity verification process."],
    ["Why is KYC important?", "It helps banks verify customer identity and prevent fraud."],
    ["How often should KYC be updated?", "As required by RBI guidelines or when your details change."],
    ["What is a fixed deposit?", "A fixed deposit is an investment where money is deposited for a fixed period at a fixed interest rate."],
    ["Can I withdraw a fixed deposit early?", "Yes, but premature withdrawal charges may apply."],
    ["What is a recurring deposit?", "A recurring deposit allows you to save a fixed amount every month."],
    ["How do I apply for a loan?", "You can apply online or visit your bank with required documents."],
    ["What types of loans are available?", "Home, personal, education, vehicle, and business loans are commonly available."],
    ["What is EMI?", "EMI stands for Equated Monthly Installment used to repay loans."],
    ["How is EMI calculated?", "EMI depends on the loan amount, interest rate, and tenure."],
    ["Can I prepay my loan?", "Yes, subject to the bank's loan terms and conditions."],
    ["What is a credit card?", "A credit card allows you to borrow money up to a credit limit."],
    ["What is a debit card?", "A debit card allows spending directly from your bank account."],
    ["How can I apply for a credit card?", "Apply online or visit your bank branch."],
    ["What should I do if my credit card is stolen?", "Block it immediately and report the loss to the bank."],
    ["How do I pay my credit card bill?", "You can pay through internet banking, UPI, NEFT, or auto-debit."],
    ["What is the credit limit?", "The maximum amount you can spend using your credit card."],
    ["What happens if I miss my credit card payment?", "Late payment charges and interest may apply."],
    ["How do I block my debit card?", "Use mobile banking, internet banking, or contact customer care."],
    ["How do I unblock my debit card?", "Contact your bank or use the banking app if the feature is available."],
    ["What is net banking?", "Net banking provides online access to banking services."],
    ["How can I register for net banking?", "Visit your bank's website and complete registration."],
    ["How can I download my bank statement?", "Download it through internet banking or mobile banking."],
    ["How can I get a passbook?", "Visit your branch and request a passbook."],
    ["How do I update my passbook?", "Use the passbook printing kiosk or visit your branch."],
    ["What is a cheque?", "A cheque is a written order instructing a bank to pay money."],
    ["How do I apply for a cheque book?", "Apply through internet banking, mobile banking, or your branch."],
    ["What is cheque clearance?", "It is the process of transferring funds after cheque verification."],
    ["How long does cheque clearance take?", "Usually 1 to 3 working days."],
    ["What is account freezing?", "A bank may freeze an account due to legal or compliance reasons."],
    ["How do I close my bank account?", "Submit an account closure form and clear all dues."],
    ["Can I have multiple bank accounts?", "Yes, you can have multiple accounts in the same or different banks."],
    ["What is IFSC code?", "IFSC identifies a specific bank branch for electronic transfers."],
    ["What is MICR code?", "MICR is used for processing cheques."],
    ["Where can I find my IFSC code?", "On your cheque book, passbook, or bank website."],
    ["What is SMS banking?", "SMS banking provides banking services via text messages."],
    ["How can I activate SMS alerts?", "Register through internet banking or your bank branch."],
    ["What is OTP?", "OTP is a One-Time Password used for secure authentication."],
    ["Why did I not receive an OTP?", "Check your network, registered mobile number, or contact the bank."],
    ["How can I change my registered email?", "Visit your branch or update through online banking."],
    ["What is a nominee?", "A nominee is the person authorized to receive account funds after the account holder's death."],
    ["Can I change my nominee?", "Yes, by submitting a nominee update request."],
    ["What is account interest?", "Interest is the money earned on your savings or deposits."],
    ["How is savings account interest calculated?", "It is calculated based on the daily closing balance."],
    ["What is overdraft?", "An overdraft allows you to withdraw more money than your account balance."],
    ["What are banking charges?", "Banks may charge fees for certain services like ATM withdrawals or account maintenance."],
    ["How can I avoid banking fraud?", "Never share your OTP, PIN, password, or CVV with anyone."],
    ["What is phishing?", "Phishing is an online fraud where criminals steal personal information."],
    ["What should I do if I receive a fake bank call?", "Do not share confidential information and report it to the bank."],
    ["Can the bank ask for my OTP?", "No, banks never ask for OTP, PIN, or passwords."],
    ["How can I report unauthorized transactions?", "Contact customer care immediately and block your account if necessary."],
    ["What is customer ID?", "A customer ID uniquely identifies a bank customer."],
    ["How do I find my customer ID?", "It is printed on your passbook, statement, or welcome kit."],
    ["What is a SWIFT code?", "A SWIFT code identifies banks for international money transfers."],
    ["Can I receive international transfers?", "Yes, using your account details and SWIFT code."],
    ["What is forex?", "Forex refers to foreign currency exchange services."],
    ["How do I apply for a locker?", "Visit your branch and submit a locker request."],
    ["What are locker charges?", "Charges vary depending on locker size and bank policy."],
    ["How do I report a failed ATM transaction?", "Contact customer care or raise a complaint through the banking app."],
    ["When will a failed ATM transaction be reversed?", "Usually within 5 to 7 working days."],
    ["What is doorstep banking?", "Doorstep banking provides selected banking services at your home."],
    ["What is digital banking?", "Digital banking allows customers to access banking services electronically."],
    ["How do I enable transaction alerts?", "Activate SMS or email alerts through your bank."],
    ["What is account maturity?", "It is the date when a fixed or recurring deposit completes its tenure."],
    ["Can I renew my fixed deposit?", "Yes, you can renew it upon maturity."],
    ["What is balance inquiry?", "Balance inquiry lets you check your account balance."],
    ["How can I contact customer care?", "Call the bank's toll-free number or use the official website."],
    ["How do I file a complaint?", "Use customer care, online grievance portal, or visit the branch."],
    ["How long does complaint resolution take?", "Most complaints are resolved within 7 working days."],
    ["What is banking customer support?", "It helps customers resolve banking-related issues."],
    ["Can I open an account online?", "Yes, many banks offer online account opening."],
    ["How can I download the banking app?", "Download it from the Google Play Store or Apple App Store."],
    ["Is mobile banking safe?", "Yes, if you use strong passwords and never share OTPs."],
    ["What should I do if I forget my UPI PIN?", "Reset it using your debit card details in the UPI app."],
    ["How do I deactivate mobile banking?", "Contact your bank or visit the branch to deactivate the service."]
]

# Convert to DataFrame
df = pd.DataFrame(data, columns=["Question", "Answer"])

# Display first 10 rows
print(df)

def formatting(data):
  return{
       "text":f"""
           {data["Question"]}
           {data["Answer"]}
           """
      
  }
dataset=dataset["train"].map(formatting)
print(dataset)


from transformers import AutoTokenizer
tokenizer=AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token=tokenizer.eos_token
def tokenize(prompt):
  result=tokenizer(prompt["text"],padding="max_length",truncation=True,max_length=128)
  result["labels"]=result["input_ids"].copy()
  return result
dataset=dataset.map(tokenize)
print(dataset)

from peft import (LoraConfig,get_peft_model)
config=LoraConfig(r=8,lora_alpha=16,
                  target_modules=["q_proj","v_proj"],
                  lora_dropout=0.1,bias="none",task_type="CAUSAL_LM")
model=get_peft_model(model,config)
model.print_trainable_parameters()

data_collator=DataCollatorForLanguageModeling(
    tokenizer=tokenizer,mlm=False
)

training_args=TrainingArguments(
    output_dir='./outputs',
    num_train_epochs=5,
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy='epoch',
    fp16=True
)

trainer=Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)
trainer.train()

model.save_pretrained("tinyllama_adapter")
tokenizer.save_pretrained("tinyllama_adapter")

device=next(model.parameters()).device
prompt="""### Question:
Can I open an account online?
### Answer:
"""

inputs=tokenizer(prompt,return_tensors="pt")
inputs={k: v.to(device) for k,v in inputs.items()}
with torch.no_grad():
  output=model.generate(**inputs,max_new_tokens=100)
print(tokenizer.decode(output[0],skip_special_tokens=True))
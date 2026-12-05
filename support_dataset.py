"""Synthetic support intent classification, with disjoint scenario templates."""
import random
LABELS=("billing","access","shipping","technical","cancel","privacy")
SCENARIOS={
"billing":(["My invoice shows {item} twice","I was charged for {item} again","Payment for {item} failed","Can I update the card for {item}","I need a receipt for {item}","The price of {item} is wrong"],["There is an unexpected fee on {item}","Where can I get the bill for {item}"]),
"access":(["I forgot my password for {item}","Cannot sign in to {item}","Reset my login for {item}","My account for {item} is locked","The verification code for {item} never arrived","I lost access to {item}"],["My credentials for {item} are rejected","Help me regain entry to {item}"]),
"shipping":(["Where is my {item} package","Track delivery of {item}","My {item} order arrived late","Change delivery address for {item}","The courier lost {item}","When will {item} ship"],["My parcel containing {item} has not arrived","Can you locate the shipment of {item}"]),
"technical":(["The {item} app crashes","An error appears in {item}","The page for {item} freezes","The {item} integration is broken","The {item} upload fails","The {item} screen is blank"],["I found a software bug in {item}","The feature in {item} stopped functioning"]),
"cancel":(["Cancel my {item} subscription","Stop renewing {item}","I want to terminate {item}","Please unsubscribe me from {item}","End my plan for {item}","Do not renew my {item} membership"],["I no longer wish to subscribe to {item}","Close my recurring plan for {item}"]),
"privacy":(["Delete my personal data from {item}","Export information stored by {item}","Who can see my data in {item}","Withdraw my data consent for {item}","Remove my personal details from {item}","Request a copy of my data from {item}"],["I want to exercise my privacy rights for {item}","Erase my personal records held by {item}"])
}
def dataset(seed=42):
    train_items=["starter","premium","business","standard","pro","basic","plus","annual"]
    test_items=["enterprise","trial","family"]
    train=[];test=[]
    for label,(a,b) in SCENARIOS.items():
        train.extend((s.format(item=i),label) for s in a for i in train_items)
        test.extend((s.format(item=i),label) for s in b for i in test_items)
    rng=random.Random(seed);rng.shuffle(train);rng.shuffle(test)
    return train,test

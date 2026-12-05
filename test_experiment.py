from experiment import dataset

def test_dataset():
    train,test=dataset()
    assert len(train)==180 and len(test)==30
    assert not ({q for q,a in train}&{q for q,a in test})
    assert dataset()==dataset()

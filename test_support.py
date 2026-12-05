from support_dataset import dataset,LABELS
from collections import Counter
def test_split():
    a,b=dataset()
    assert len(a)==288 and len(b)==36
    assert not ({x for x,_ in a}&{x for x,_ in b})
    assert set(Counter(y for _,y in a))==set(LABELS)
    assert set(Counter(y for _,y in b).values())=={6}
    assert dataset()==dataset()
def test_disjoint_templates():
    from support_dataset import SCENARIOS
    for a,b in SCENARIOS.values():
        assert not set(a)&set(b)

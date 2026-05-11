import json

with open('CIE_en/train.json','r',encoding='utf-8') as f:
    en_list = json.load(f)

rel_dict = {}
for lin in en_list:
    print(lin)

    spo_list = lin['spo_list']
    for li in spo_list:
        print(li)
        rel = 'rel'
        if rel not in rel_dict:
            rel_dict[rel] = len(rel_dict)
a_dict = {}
for lin in rel_dict:
    a_dict[str(rel_dict[lin])] = lin


rel2id = [a_dict,rel_dict]
with open('CIE_en/rel2id.json','w',encoding='utf-8') as f:
    json.dump(rel2id,f,ensure_ascii=False,indent=4)
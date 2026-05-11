import json

with open('data/CIE_en/train.json','r',encoding='utf-8') as f:
    en_list = json.load(f)

with open('data/CIE/train.json','r',encoding='utf-8') as f:
    zh_list = json.load(f)


import random

total_list = []
entity_list,rel_list = [],[]


total_list_E = []
for lin in en_list:
    spo_list = lin['spo_list']
    for li in spo_list:
        if li[0] not in entity_list:
            entity_list.append(li[0])
        if li[2] not in entity_list:
            entity_list.append(li[2])
        if li[1] not in rel_list:
            rel_list.append(li[1])
        total_list.append(li[0]+'\t'+li[1]+'\t'+li[2])
        total_list_E.append(li[0]+'\t'+li[2]+'\t'+li[1])

for lin in zh_list:
    spo_list = lin['spo_list']
    for li in spo_list:
        if li[0] not in entity_list:
            entity_list.append(li[0])
        if li[2] not in entity_list:
            entity_list.append(li[2])
        if li[1] not in rel_list:
            rel_list.append(li[1])
        total_list.append(li[0]+'\t'+li[1]+'\t'+li[2])
        total_list_E.append(li[0]+'\t'+li[2]+'\t'+li[1])


random.shuffle(total_list)
random.shuffle(total_list_E)

with open('TransH/data/train.txt', 'w', encoding='utf-8') as f0:
    with open('TransH/data/valid.txt', 'w', encoding='utf-8') as f1:
        with open('TransH/data/test.txt', 'w', encoding='utf-8') as f2:
            for i in range(len(total_list)):
                if i<1000:
                    f1.write(total_list[i]+'\n')
                    f2.write(total_list[i]+'\n')
                else:
                    f0.write(total_list[i]+'\n')


with open('TransH/data/entity2id.txt', 'w', encoding='utf-8') as f7:
    with open('TransH/data/relation2id.txt', 'w', encoding='utf-8') as f8:
        for i in range(len(entity_list)):
            f7.write(entity_list[i].strip() + '\t' + str(i) + '\n')
        for i in range(len(rel_list)):
            f8.write(rel_list[i].strip() + '\t' + str(i) + '\n')


with open('transE/data/train.txt', 'w', encoding='utf-8') as f0:
    with open('transE/data/valid.txt', 'w', encoding='utf-8') as f1:
        with open('transE/data/test.txt', 'w', encoding='utf-8') as f2:
            for i in range(len(total_list)):
                if i<1000:
                    f1.write(total_list_E[i]+'\n')
                    f2.write(total_list_E[i]+'\n')
                else:
                    f0.write(total_list_E[i]+'\n')


with open('transE/data/entity2id.txt', 'w', encoding='utf-8') as f7:
    with open('transE/data/relation2id.txt', 'w', encoding='utf-8') as f8:
        for i in range(len(entity_list)):
            f7.write(entity_list[i].strip() + '\t' + str(i) + '\n')
        for i in range(len(rel_list)):
            f8.write(rel_list[i].strip() + '\t' + str(i) + '\n')
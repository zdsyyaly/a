
tmp_list = []
with open('../../TransH/data/test.txt','r',encoding='utf-8') as f:
    for lin in f:
        lin_list = lin.split('\t')
        tmp_list.append(lin_list[0]+'\t'+lin_list[2].strip()+'\t'+lin_list[1]+'\n')


with open('test.txt','w',encoding='utf-8') as f:
    for lin in tmp_list:
        f.write(lin)
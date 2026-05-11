import json
from py2neo import Graph
from tqdm import tqdm

class DataImport():
    def __init__(self):
        self.g = Graph(
            host="127.0.0.1",  # neo4j 搭载服务器的ip地址，ifconfig可获取到
            port=7687,  # neo4j 服务器监听的端口号
            user="neo4j",  # 数据库user name，如果没有更改过，应该是neo4j
            password="123456")


    def import_db(self):
        sqls = ['match (n) detach delete n']
        with open('data/CIE_en/train.json', 'r', encoding='utf-8') as f:
            en_list = json.load(f)

        with open('data/CIE/train.json', 'r', encoding='utf-8') as f:
            zh_list = json.load(f)



        for lin in tqdm(zh_list):
            spo_list = lin['spo_list']
            for li in spo_list:
                start_entity = li[0]
                end_entity = li[2]
                li_list = li[1].split('/')
                start_label = li_list[0]
                end_label = li_list[2]
                rel = li_list[1]
                sqls.append("merge (n:%s{name:'%s'})" % (start_label, start_entity))
                sqls.append("merge (n:%s{name:'%s'})" % (end_label, end_entity))
                sqls.append(
                    "match (p:%s),(q:%s) where p.name='%s' and q.name='%s' merge (p)-[rel:%s]->(q)" % (
                        start_label, end_label, start_entity, end_entity, rel))

        for lin in tqdm(en_list):
            spo_list = lin['spo_list']
            for li in spo_list:
                start_entity = li[0]
                end_entity = li[2]
                li_list = li[1].split('/')
                start_label = li_list[0]
                end_label = li_list[2]
                rel = li_list[1]
                sqls.append("merge (n:%s{name:'%s'})" % (start_label, start_entity))
                sqls.append("merge (n:%s{name:'%s'})" % (end_label, end_entity))
                sqls.append(
                    "match (p:%s),(q:%s) where p.name='%s' and q.name='%s' merge (p)-[rel:%s]->(q)" % (
                        start_label, end_label, start_entity, end_entity, rel))
        for sql in tqdm(sqls):
            try:
                self.g.run(sql)
            except Exception as e:
                # print(e)
                continue



if __name__ == '__main__':
    handle = DataImport()
    handle.import_db()

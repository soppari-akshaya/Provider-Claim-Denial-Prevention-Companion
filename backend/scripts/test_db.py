from app.db import get_conn
conn=get_conn(); cur=conn.cursor(); cur.execute('SELECT DATABASE(), VERSION()'); print(cur.fetchone()); cur.close(); conn.close()

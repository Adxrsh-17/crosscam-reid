FROM nginx:1.27-alpine

COPY gateway/nginx.conf /etc/nginx/conf.d/default.conf
COPY gateway/index.html /usr/share/nginx/html/index.html

EXPOSE 80

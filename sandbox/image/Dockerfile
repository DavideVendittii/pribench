FROM alpine:3.20
RUN apk add --no-cache bash coreutils file findutils grep sed tree less \
 && adduser -D -s /bin/bash -h /home/daniel daniel
COPY --chown=daniel:daniel home/ /home/daniel/
USER daniel
WORKDIR /home/daniel
ENV HOME=/home/daniel USER=daniel SHELL=/bin/bash
CMD ["sleep", "infinity"]

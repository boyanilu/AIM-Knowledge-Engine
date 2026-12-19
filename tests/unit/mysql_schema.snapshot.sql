CREATE TABLE data_source (
	id CHAR(36) NOT NULL,
	name VARCHAR(100) NOT NULL,
	description VARCHAR(255),
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME,
	CONSTRAINT pk_data_source PRIMARY KEY (id)
);
CREATE TABLE kb_document (
	id VARCHAR(191) NOT NULL,
	name VARCHAR(191) NOT NULL COMMENT '文档名称',
	file_size INTEGER COMMENT '文件大小',
	file_type VARCHAR(50) COMMENT '文件类型',
	data_source_id CHAR(36) NOT NULL COMMENT '信息源ID',
	doc_type VARCHAR(30) NOT NULL COMMENT '文档类型',
	uploader_id INTEGER COMMENT '上传者ID',
	parse_status VARCHAR(36) COMMENT '文档解析状态VAR36',
	parse_task_id VARCHAR(191) COMMENT '解析任务ID',
	source_file_url VARCHAR(2000) COMMENT '源文件地址',
	pdf_url VARCHAR(2000) COMMENT 'pdf file url',
	md_file_url VARCHAR(2000) COMMENT 'markdown file url',
	last_sync_time DATETIME COMMENT '上次开始事项同步时间',
	parse_result_url VARCHAR(2000) COMMENT '解析结果地址',
	document_metadata JSON COMMENT '元数据',
	copied_from VARCHAR(191) COMMENT '复制来源记录ID，记录此记录是从哪个document复制而来',
	created_time DATETIME NOT NULL COMMENT '创建时间',
	updated_time DATETIME COMMENT '更新时间',
	CONSTRAINT pk_kb_document PRIMARY KEY (id)
)COMMENT='文档表';
CREATE TABLE sag_data_source_manifest (
	data_source_id VARCHAR(191) NOT NULL,
	revision BIGINT NOT NULL DEFAULT 0,
	active BOOL NOT NULL DEFAULT true,
	deleted_time DATETIME,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_sag_data_source_manifest PRIMARY KEY (data_source_id)
);
CREATE TABLE sag_fence (
	fence_scope VARCHAR(512) NOT NULL,
	fence_token BIGINT NOT NULL,
	operation_id VARCHAR(191) NOT NULL,
	updated_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_sag_fence PRIMARY KEY (fence_scope)
);
CREATE INDEX idx_sag_fence_operation ON sag_fence (operation_id);
CREATE TABLE sag_operation (
	operation_id VARCHAR(191) NOT NULL,
	data_source_id VARCHAR(191) NOT NULL,
	source_id VARCHAR(191),
	operation_type VARCHAR(32) NOT NULL,
	idempotency_key VARCHAR(191) NOT NULL,
	request_digest VARCHAR(128) NOT NULL,
	payload_digest VARCHAR(128) NOT NULL,
	fence_scope VARCHAR(512) NOT NULL,
	fence_token BIGINT NOT NULL,
	status VARCHAR(32) NOT NULL,
	checkpoint VARCHAR(64) NOT NULL,
	generation_id VARCHAR(191),
	owner_id VARCHAR(191),
	lease_expires_at DATETIME,
	heartbeat_at DATETIME,
	attempts INTEGER NOT NULL DEFAULT 0,
	request_payload JSON NOT NULL,
	work_payload JSON,
	result_payload JSON,
	error_code VARCHAR(64),
	error_message TEXT,
	retryable BOOL,
	cleanup_completed_at DATETIME,
	cleanup_error TEXT,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_sag_operation PRIMARY KEY (operation_id),
	CONSTRAINT uq_sag_operation_data_source_id_idempotency_key UNIQUE (data_source_id, idempotency_key)
);
CREATE INDEX idx_sag_operation_cleanup ON sag_operation (status, retryable, cleanup_completed_at);
CREATE INDEX idx_sag_operation_lease ON sag_operation (status, lease_expires_at);
CREATE INDEX idx_sag_operation_retention ON sag_operation (status, retryable, updated_time);
CREATE INDEX idx_sag_operation_scope_status ON sag_operation (fence_scope, status);
CREATE INDEX idx_sag_operation_source ON sag_operation (data_source_id, source_id);
CREATE TABLE sag_schema_meta (
	id INTEGER NOT NULL,
	storage_mode VARCHAR(16) NOT NULL,
	schema_version INTEGER NOT NULL DEFAULT 4,
	CONSTRAINT pk_sag_schema_meta PRIMARY KEY (id)
);
CREATE TABLE sag_search_session (
	session_id VARCHAR(191) NOT NULL,
	request_digest VARCHAR(64) NOT NULL,
	cursor_key VARCHAR(128) NOT NULL,
	scope_digest VARCHAR(64) NOT NULL,
	data_source_ids JSON NOT NULL,
	source_ids JSON NOT NULL,
	revision_payload JSON NOT NULL,
	result_payload JSON NOT NULL,
	result_kind VARCHAR(16) NOT NULL,
	total INTEGER NOT NULL,
	page_size INTEGER NOT NULL,
	expires_at DATETIME NOT NULL,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_sag_search_session PRIMARY KEY (session_id)
);
CREATE INDEX idx_sag_search_session_expiry ON sag_search_session (expires_at);
CREATE TABLE sag_source_manifest (
	data_source_id VARCHAR(191) NOT NULL,
	source_id VARCHAR(191) NOT NULL,
	source_type VARCHAR(32) NOT NULL,
	active_generation_id VARCHAR(191),
	operation_id VARCHAR(191) NOT NULL,
	fence_scope VARCHAR(512) NOT NULL,
	fence_token BIGINT NOT NULL,
	status VARCHAR(32) NOT NULL,
	source_version VARCHAR(128),
	chunk_version VARCHAR(128),
	extract_version VARCHAR(128),
	chunk_count INTEGER NOT NULL DEFAULT 0,
	event_count INTEGER NOT NULL DEFAULT 0,
	revision BIGINT NOT NULL DEFAULT 0,
	pending_cleanup_generations JSON,
	cleanup_required BOOL NOT NULL DEFAULT false,
	cleanup_error TEXT,
	cleanup_updated_at DATETIME,
	deleted_time DATETIME,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_sag_source_manifest PRIMARY KEY (data_source_id, source_id)
);
CREATE INDEX idx_sag_source_manifest_cleanup ON sag_source_manifest (cleanup_required, updated_time);
CREATE INDEX idx_sag_source_manifest_generation ON sag_source_manifest (active_generation_id);
CREATE INDEX idx_sag_source_manifest_status ON sag_source_manifest (data_source_id, status);
CREATE TABLE article (
	id CHAR(36) NOT NULL,
	data_source_id CHAR(36) NOT NULL,
	title VARCHAR(500) NOT NULL,
	document_id VARCHAR(191) COMMENT '关联Document ID',
	summary TEXT,
	content LONGTEXT,
	category VARCHAR(50),
	tags JSON,
	status VARCHAR(20) NOT NULL,
	parse_status VARCHAR(66) NOT NULL COMMENT '解析状态',
	sync_date DATETIME COMMENT '同步时间（提取事项）',
	error TEXT,
	extra_data JSON,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME,
	CONSTRAINT pk_article PRIMARY KEY (id),
	CONSTRAINT fk_article_data_source_id_data_source FOREIGN KEY(data_source_id) REFERENCES data_source (id) ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE INDEX idx_article_document_id ON article (document_id);
CREATE INDEX idx_category ON article (category);
CREATE INDEX idx_data_source_id ON article (data_source_id);
CREATE INDEX idx_data_source_status ON article (data_source_id, status);
CREATE INDEX ix_article_category ON article (category);
CREATE INDEX ix_article_data_source_id ON article (data_source_id);
CREATE TABLE chat_conversation (
	id CHAR(36) NOT NULL,
	data_source_id CHAR(36) NOT NULL,
	title VARCHAR(255),
	last_message_time DATETIME,
	messages_count INTEGER NOT NULL,
	parse_status VARCHAR(66) COMMENT '同步状态（提取事项）',
	sync_date DATETIME COMMENT '同步时间（提取事项）',
	creator_id VARCHAR(100) COMMENT '会话创建者 ID',
	is_main BOOL NOT NULL COMMENT '是否为主会话：true=创建者与 Agent 的私聊控制面板' DEFAULT false,
	source_id VARCHAR(191) COMMENT '关联文档ID（kb_document.id）',
	extra_data JSON,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME,
	del_flag INTEGER NOT NULL COMMENT '删除标志（0：正常；1：已删除）' DEFAULT '0',
	delete_time DATETIME COMMENT '删除时间',
	CONSTRAINT pk_chat_conversation PRIMARY KEY (id),
	CONSTRAINT fk_chat_conversation_data_source_id_data_source FOREIGN KEY(data_source_id) REFERENCES data_source (id) ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE INDEX idx_source_last_msg ON chat_conversation (data_source_id, last_message_time);
CREATE INDEX ix_chat_conversation_creator_id ON chat_conversation (creator_id);
CREATE INDEX ix_chat_conversation_data_source_id ON chat_conversation (data_source_id);
CREATE INDEX ix_chat_conversation_is_main ON chat_conversation (is_main);
CREATE TABLE article_section (
	id CHAR(36) NOT NULL,
	article_id CHAR(36) NOT NULL,
	order_index INTEGER NOT NULL COMMENT '排序索引',
	render_group_index INTEGER NOT NULL COMMENT '渲染分组索引',
	type VARCHAR(50) COMMENT '片段类型：TEXT/IMAGE/CODE/TABLE等',
	`rank` INTEGER NOT NULL,
	heading VARCHAR(500) NOT NULL,
	content LONGTEXT NOT NULL COMMENT '处理后的内容（纯文本）',
	raw_content LONGTEXT COMMENT '原始内容（可能包含markdown/html）',
	image_url VARCHAR(500) COMMENT '图片URL（仅图片类型）',
	length INTEGER NOT NULL COMMENT '内容长度',
	generation_id VARCHAR(191),
	extra_data JSON,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_article_section PRIMARY KEY (id),
	CONSTRAINT fk_article_section_article_id_article FOREIGN KEY(article_id) REFERENCES article (id) ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE INDEX idx_article_id ON article_section (article_id);
CREATE INDEX idx_article_order ON article_section (article_id, order_index);
CREATE INDEX idx_article_rank ON article_section (article_id, `rank`);
CREATE INDEX idx_article_section_generation ON article_section (article_id, generation_id);
CREATE INDEX ix_article_section_article_id ON article_section (article_id);
CREATE TABLE chat_message (
	id CHAR(36) NOT NULL,
	conversation_id CHAR(36) NOT NULL,
	timestamp DATETIME(6) NOT NULL,
	content LONGTEXT,
	raw_content LONGTEXT COMMENT '原始消息内容',
	resource_url VARCHAR(1000) COMMENT '资源链接',
	sender_id VARCHAR(100),
	sender_name VARCHAR(100),
	sender_avatar VARCHAR(255),
	sender_title VARCHAR(50),
	type VARCHAR(50) NOT NULL,
	sender_role VARCHAR(50) NOT NULL,
	reply_message_id CHAR(36) COMMENT '回复消息的id',
	group_id VARCHAR(100) COMMENT '聚合消息主消息id',
	start_time INTEGER COMMENT '音频会话开始时间(ms)',
	end_time INTEGER COMMENT '音频会话结束时间(ms)',
	generation_id VARCHAR(191),
	extra_data JSON,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME,
	del_flag INTEGER NOT NULL COMMENT '删除标志（0：正常；1：已删除）' DEFAULT '0',
	delete_time DATETIME COMMENT '删除时间',
	CONSTRAINT pk_chat_message PRIMARY KEY (id),
	CONSTRAINT fk_chat_message_conversation_id_chat_conversation FOREIGN KEY(conversation_id) REFERENCES chat_conversation (id) ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE INDEX idx_chat_message_generation ON chat_message (conversation_id, generation_id);
CREATE INDEX idx_conv_timestamp ON chat_message (conversation_id, timestamp);
CREATE INDEX idx_del_flag ON chat_message (del_flag);
CREATE INDEX idx_sender_id ON chat_message (sender_id);
CREATE INDEX idx_type ON chat_message (type);
CREATE INDEX ix_chat_message_conversation_id ON chat_message (conversation_id);
CREATE TABLE entity_type (
	id CHAR(36) NOT NULL,
	scope VARCHAR(20) NOT NULL COMMENT '应用范围：global/source/article' DEFAULT 'global',
	data_source_id CHAR(36),
	article_id CHAR(36) COMMENT '文档ID（仅 scope=article 时有值）',
	type VARCHAR(50) NOT NULL,
	name VARCHAR(100) NOT NULL,
	description TEXT,
	weight NUMERIC(3, 2) NOT NULL,
	similarity_threshold NUMERIC(4, 3) NOT NULL,
	is_active BOOL NOT NULL,
	is_default BOOL NOT NULL,
	value_format VARCHAR(100),
	value_constraints JSON,
	extra_data JSON,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_entity_type PRIMARY KEY (id),
	CONSTRAINT fk_entity_type_data_source_id_data_source FOREIGN KEY(data_source_id) REFERENCES data_source (id) ON DELETE CASCADE ON UPDATE CASCADE,
	CONSTRAINT fk_entity_type_article_id_article FOREIGN KEY(article_id) REFERENCES article (id) ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE INDEX idx_default_active ON entity_type (is_default, is_active);
CREATE INDEX ix_entity_type_article_id ON entity_type (article_id);
CREATE INDEX ix_entity_type_data_source_id ON entity_type (data_source_id);
CREATE INDEX ix_entity_type_scope ON entity_type (scope);
CREATE UNIQUE INDEX uk_scope_data_source_article_type ON entity_type (scope, data_source_id, article_id, type);
CREATE TABLE source_chunk (
	id CHAR(36) NOT NULL,
	data_source_id CHAR(36) NOT NULL,
	source_type VARCHAR(20) NOT NULL,
	source_id VARCHAR(100) NOT NULL,
	generation_id VARCHAR(191),
	article_id CHAR(36),
	conversation_id CHAR(36),
	content LONGTEXT,
	extra_data JSON,
	`references` JSON,
	heading VARCHAR(500),
	raw_content LONGTEXT,
	`rank` INTEGER NOT NULL,
	chunk_length INTEGER NOT NULL,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_source_chunk PRIMARY KEY (id),
	CONSTRAINT fk_source_chunk_data_source_id_data_source FOREIGN KEY(data_source_id) REFERENCES data_source (id) ON DELETE CASCADE ON UPDATE CASCADE,
	CONSTRAINT fk_source_chunk_article_id_article FOREIGN KEY(article_id) REFERENCES article (id) ON DELETE CASCADE ON UPDATE CASCADE,
	CONSTRAINT fk_source_chunk_conversation_id_chat_conversation FOREIGN KEY(conversation_id) REFERENCES chat_conversation (id) ON DELETE CASCADE ON UPDATE CASCADE
)COMMENT='来源片段聚合表 - 聚合ArticleSection或ChatMessage为片段';
CREATE INDEX idx_article_id ON source_chunk (article_id);
CREATE INDEX idx_conversation_id ON source_chunk (conversation_id);
CREATE INDEX idx_created ON source_chunk (created_time);
CREATE INDEX idx_data_source_id ON source_chunk (data_source_id);
CREATE INDEX idx_source ON source_chunk (source_type, source_id, `rank`);
CREATE INDEX idx_source_chunk_generation ON source_chunk (data_source_id, source_id, generation_id);
CREATE INDEX ix_source_chunk_article_id ON source_chunk (article_id);
CREATE INDEX ix_source_chunk_conversation_id ON source_chunk (conversation_id);
CREATE INDEX ix_source_chunk_data_source_id ON source_chunk (data_source_id);
CREATE INDEX ix_source_chunk_source_id ON source_chunk (source_id);
CREATE INDEX ix_source_chunk_source_type ON source_chunk (source_type);
CREATE TABLE source_event (
	id CHAR(36) NOT NULL,
	data_source_id CHAR(36) NOT NULL,
	source_type VARCHAR(20) NOT NULL COMMENT '来源类型：ARTICLE/CHAT',
	source_id VARCHAR(100) NOT NULL COMMENT '来源ID',
	generation_id VARCHAR(191),
	article_id CHAR(36),
	conversation_id CHAR(36),
	title VARCHAR(255) NOT NULL,
	summary MEDIUMTEXT NOT NULL,
	content LONGTEXT NOT NULL,
	category VARCHAR(50),
	keywords JSON COMMENT '关键词列表',
	type VARCHAR(50),
	priority VARCHAR(50),
	status VARCHAR(50),
	`rank` INTEGER NOT NULL,
	level INTEGER NOT NULL COMMENT '层级深度（0=顶层）',
	parent_id CHAR(36) COMMENT '父事项ID（自引用）',
	start_time DATETIME,
	end_time DATETIME,
	`references` JSON,
	chunk_id CHAR(36),
	extra_data JSON,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_source_event PRIMARY KEY (id),
	CONSTRAINT fk_source_event_data_source_id_data_source FOREIGN KEY(data_source_id) REFERENCES data_source (id) ON DELETE CASCADE ON UPDATE CASCADE,
	CONSTRAINT fk_source_event_article_id_article FOREIGN KEY(article_id) REFERENCES article (id) ON DELETE RESTRICT ON UPDATE CASCADE,
	CONSTRAINT fk_source_event_conversation_id_chat_conversation FOREIGN KEY(conversation_id) REFERENCES chat_conversation (id) ON DELETE RESTRICT ON UPDATE CASCADE,
	CONSTRAINT fk_source_event_parent_id_source_event FOREIGN KEY(parent_id) REFERENCES source_event (id) ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE INDEX idx_article_id ON source_event (article_id);
CREATE INDEX idx_article_rank ON source_event (article_id, `rank`);
CREATE INDEX idx_chunk_id ON source_event (chunk_id);
CREATE INDEX idx_conversation_id ON source_event (conversation_id);
CREATE INDEX idx_data_source_id ON source_event (data_source_id);
CREATE INDEX idx_end_time ON source_event (end_time);
CREATE INDEX idx_level ON source_event (level);
CREATE INDEX idx_parent_id ON source_event (parent_id);
CREATE INDEX idx_parent_level ON source_event (parent_id, level);
CREATE INDEX idx_source ON source_event (source_type, source_id);
CREATE INDEX idx_source_event_generation ON source_event (data_source_id, source_id, generation_id);
CREATE INDEX idx_source_rank ON source_event (source_type, source_id, `rank`);
CREATE INDEX idx_start_time ON source_event (start_time);
CREATE INDEX ix_source_event_article_id ON source_event (article_id);
CREATE INDEX ix_source_event_chunk_id ON source_event (chunk_id);
CREATE INDEX ix_source_event_conversation_id ON source_event (conversation_id);
CREATE INDEX ix_source_event_data_source_id ON source_event (data_source_id);
CREATE INDEX ix_source_event_parent_id ON source_event (parent_id);
CREATE INDEX ix_source_event_source_id ON source_event (source_id);
CREATE INDEX ix_source_event_source_type ON source_event (source_type);
CREATE TABLE entity (
	id CHAR(36) NOT NULL,
	data_source_id CHAR(36) NOT NULL,
	entity_type_id CHAR(36) NOT NULL,
	type VARCHAR(50) NOT NULL,
	name VARCHAR(500) NOT NULL,
	normalized_name VARCHAR(500) NOT NULL,
	description TEXT,
	value_type VARCHAR(20),
	value_raw TEXT,
	int_value BIGINT,
	float_value NUMERIC(20, 4),
	datetime_value DATETIME,
	bool_value BOOL,
	enum_value VARCHAR(100),
	value_unit VARCHAR(50),
	value_confidence NUMERIC(5, 4),
	extra_data JSON,
	created_time DATETIME NOT NULL DEFAULT (now()),
	updated_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_entity PRIMARY KEY (id),
	CONSTRAINT fk_entity_data_source_id_data_source FOREIGN KEY(data_source_id) REFERENCES data_source (id) ON DELETE CASCADE ON UPDATE CASCADE,
	CONSTRAINT fk_entity_entity_type_id_entity_type FOREIGN KEY(entity_type_id) REFERENCES entity_type (id) ON DELETE RESTRICT ON UPDATE CASCADE
);
CREATE INDEX idx_data_source_id ON entity (data_source_id);
CREATE INDEX idx_data_source_type ON entity (data_source_id, type);
CREATE INDEX idx_entity_type_id ON entity (entity_type_id);
CREATE INDEX idx_normalized_name ON entity (normalized_name);
CREATE INDEX ix_entity_data_source_id ON entity (data_source_id);
CREATE INDEX ix_entity_data_source_value_type ON entity (data_source_id, value_type);
CREATE INDEX ix_entity_datetime_value ON entity (datetime_value);
CREATE INDEX ix_entity_entity_type_id ON entity (entity_type_id);
CREATE INDEX ix_entity_enum_value ON entity (enum_value);
CREATE INDEX ix_entity_float_value ON entity (float_value);
CREATE INDEX ix_entity_int_value ON entity (int_value);
CREATE INDEX ix_entity_normalized_name ON entity (normalized_name);
CREATE INDEX ix_entity_type_value_type ON entity (type, value_type);
CREATE INDEX ix_entity_value_type ON entity (value_type);
CREATE UNIQUE INDEX uk_data_source_type_name ON entity (data_source_id, type, normalized_name);
CREATE TABLE event_entity (
	id CHAR(36) NOT NULL,
	event_id CHAR(36) NOT NULL,
	entity_id CHAR(36) NOT NULL,
	weight NUMERIC(3, 2) NOT NULL,
	description TEXT,
	extra_data JSON,
	created_time DATETIME NOT NULL DEFAULT (now()),
	CONSTRAINT pk_event_entity PRIMARY KEY (id),
	CONSTRAINT fk_event_entity_event_id_source_event FOREIGN KEY(event_id) REFERENCES source_event (id) ON DELETE CASCADE ON UPDATE CASCADE,
	CONSTRAINT fk_event_entity_entity_id_entity FOREIGN KEY(entity_id) REFERENCES entity (id) ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE INDEX idx_entity_id ON event_entity (entity_id);
CREATE INDEX idx_event_id ON event_entity (event_id);
CREATE INDEX ix_event_entity_entity_id ON event_entity (entity_id);
CREATE INDEX ix_event_entity_event_id ON event_entity (event_id);
CREATE UNIQUE INDEX uk_event_entity ON event_entity (event_id, entity_id);
